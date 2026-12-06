"""Compressor forward: shape-specialized TileLang, no host tensor computation.

Projection -> deterministic partial reduction/state/metadata -> stable pooling.
Optional BF16 RMSNorm and tail RoPE follow in a separate kernel.
The immutable historical state cache remains live until pooling finishes.
cache_mode 2 addresses one ring block per sequence, and block id 0 is valid.
cache_mode 1 addresses a paged table, where block id 0 is the skip sentinel.
"""

from dataclasses import dataclass

import tilelang.ascend.language as T
from tvm.ir import Op


@dataclass(frozen=True)
class Config:
    tokens: int
    sequences: int
    hidden: int
    dim: int
    ratio: int
    overlap: int
    cache_mode: int = 2
    block_size: int = 128
    blocks: int = 1
    pages: int = 1
    norm: bool = False
    rope: bool = False
    rope_head_dim: int = 0
    freq_len: int = 0

    def __post_init__(self):
        if self.hidden not in (4096, 7168):
            raise ValueError("hidden must be 4096 or 7168")
        if (self.overlap, self.ratio, self.dim) not in (
            (2, 2, 512),
            (2, 2, 128),
        ):
            raise ValueError("unsupported compressor configuration")
        if not 1 <= self.sequences <= min(self.tokens, 4096) or self.tokens > 131072:
            raise ValueError("invalid packed shape")
        if self.cache_mode not in (1, 2):
            raise ValueError("cache_mode must be 1 (paged) or 2 (ring)")
        if self.block_size < 1 or self.blocks < 1 or self.pages < 1:
            raise ValueError("invalid state cache geometry")
        if self.cache_mode == 2 and self.pages != 1:
            raise ValueError("ring cache_mode uses one block per sequence")
        if self.rope:
            if self.rope_head_dim <= 0 or self.rope_head_dim > self.dim or self.rope_head_dim % 2:
                raise ValueError("rope_head_dim must be a positive even size within head_dim")
            if self.freq_len < 1:
                raise ValueError("rope requires a frequency table")
        elif self.rope_head_dim or self.freq_len:
            raise ValueError("rope_head_dim and freq_len require rope")

    @property
    def width(self):
        return self.overlap * self.dim

    @property
    def slots(self):
        return self.overlap * self.ratio

    @property
    def capacity(self):
        return min(self.tokens, self.tokens // self.ratio + self.sequences)

    @property
    def splits(self):
        output_tiles = ((self.tokens + 127) // 128) * (self.width // 128)
        return max(1, 28 // output_tiles)

    @property
    def projection_blocks(self):
        return min(28, ((self.tokens + 127) // 128) * (self.width // 128) * self.splits)

    @property
    def pool_blocks(self):
        return min(56, self.capacity * (self.dim // 64))


def _round_projection(values):
    """Round a completed projection to BF16 and widen it for FP32 consumers."""
    return T.simd.vcvt(T.simd.vcvt(values, "bfloat16", round="ROUND_R"), "float32")


def projection(cfg):
    nt, h, width, splits = cfg.tokens, cfg.hidden, cfg.width, cfg.splits
    bm, bn, bk = 128, 128, 256
    mt, nw = (nt + bm - 1) // bm, width // bn
    tasks = mt * nw * splits
    blocks = cfg.projection_blocks
    ksteps = ((h + bk - 1) // bk + splits - 1) // splits

    @T.prim_func
    def projection_kernel(
        X: T.Tensor((nt, h), "bfloat16"),
        Wkv: T.Tensor((width, h), "bfloat16"),
        Ws: T.Tensor((width, h), "bfloat16"),
        Pkv: T.Tensor((splits, nt, width), "float32"),
        Ps: T.Tensor((splits, nt, width), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            xl = T.alloc_l1((bm, bk), "bfloat16")
            kl = T.alloc_l1((bn, bk), "bfloat16")
            sl = T.alloc_l1((bn, bk), "bfloat16")
            ka = T.alloc_l0c((bm, bn), "float32")
            sa = T.alloc_l0c((bm, bn), "float32")
            for it in T.serial((tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < tasks:
                    split = task % splits
                    col = task // splits % nw
                    row = task // (splits * nw)
                    for step in T.Pipelined(ksteps, num_stages=2):
                        k = (step * splits + split) * bk
                        T.copy(X[row * bm : (row + 1) * bm, k : k + bk], xl)
                        T.copy(Wkv[col * bn : (col + 1) * bn, k : k + bk], kl)
                        T.copy(Ws[col * bn : (col + 1) * bn, k : k + bk], sl)
                        T.gemm(xl, kl, ka, transpose_B=True, clear_accum=step == 0)
                        T.gemm(xl, sl, sa, transpose_B=True, clear_accum=step == 0)
                    T.copy(
                        ka,
                        Pkv[split, row * bm : (row + 1) * bm, col * bn : (col + 1) * bn],
                    )
                    T.copy(
                        sa,
                        Ps[split, row * bm : (row + 1) * bm, col * bn : (col + 1) * bn],
                    )

    return projection_kernel


def reduce_state_metadata(cfg):
    nt, ns, width, ratio, splits = (
        cfg.tokens,
        cfg.sequences,
        cfg.width,
        cfg.ratio,
        cfg.splits,
    )
    tiles, rows = width // 128, 8
    projection_tasks = ((nt + rows - 1) // rows) * tiles
    block_size, cache_mode = cfg.block_size, cfg.cache_mode
    page_extent = 1 if cache_mode == 2 else cfg.pages
    row_count = page_extent * block_size
    units = row_count * tiles
    cores = 56
    state_shape = (cfg.blocks, block_size, 2 * width)
    table_shape = (ns,) if cache_mode == 2 else (ns, cfg.pages)

    @T.prim_func
    def reduce_state_kernel(
        Pkv: T.Tensor((splits, nt, width), "float32"),
        Ps: T.Tensor((splits, nt, width), "float32"),
        Ape: T.Tensor((ratio, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int32"),
        StateIn: T.Tensor(state_shape, "float32"),
        Table: T.Tensor(table_shape, "int32"),
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        StateOut: T.Tensor(state_shape, "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        PastOut: T.Tensor((ns,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            pk = T.alloc_shared((rows, 128), "float32")
            ps = T.alloc_shared((rows, 128), "float32")
            ak = T.alloc_shared((rows, 128), "float32")
            ass = T.alloc_shared((rows, 128), "float32")
            ape = T.alloc_shared((128,), "float32")
            T.annotate_buffer_versions({pk: 2, ps: 2, ak: 1, ass: 1, ape: 1})
            seq = T.alloc_var("int32")
            lo = T.alloc_var("int32")
            hi = T.alloc_var("int32")
            for it in T.serial((projection_tasks + cores - 1) // cores):
                task = it * cores + bx
                if task < projection_tasks:
                    first = task // tiles * rows
                    channel = task % tiles * 128
                    count = T.min(rows, nt - first)
                    with T.SimdVF():
                        for row in T.serial(count):
                            for chunk in T.unroll(2):
                                zero = T.simd.vdup(0.0, "float32")
                                T.simd.vsts(ak[row, chunk * 64], zero)
                                T.simd.vsts(ass[row, chunk * 64], zero)
                    for split in T.Pipelined(splits, num_stages=2):
                        T.copy(
                            Pkv[split, first : first + count, channel : channel + 128],
                            pk[:count, :],
                        )
                        T.copy(
                            Ps[split, first : first + count, channel : channel + 128],
                            ps[:count, :],
                        )
                        with T.SimdVF():
                            for row in T.serial(count):
                                for chunk in T.unroll(2):
                                    offset = chunk * 64
                                    T.simd.vsts(
                                        ak[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ak[row, offset]),
                                            T.simd.vld(pk[row, offset]),
                                        ),
                                    )
                                    T.simd.vsts(
                                        ass[row, offset],
                                        T.simd.vadd(
                                            T.simd.vld(ass[row, offset]),
                                            T.simd.vld(ps[row, offset]),
                                        ),
                                    )
                    for row in T.serial(count):
                        token = first + row
                        lo = 0
                        hi = ns
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if Cu[mid + 1] <= token:
                                lo = mid + 1
                            else:
                                hi = mid
                        seq = lo
                        pos = T.cast(Past[seq], "int64") + T.cast(token - Cu[seq], "int64")
                        T.copy(
                            Ape[T.cast(pos % ratio, "int32"), channel : channel + 128],
                            ape,
                        )
                        with T.SimdVF():
                            for chunk in T.unroll(2):
                                offset = chunk * 64
                                T.simd.vsts(ak[row, offset], _round_projection(T.simd.vld(ak[row, offset])))
                                T.simd.vsts(
                                    ass[row, offset],
                                    T.simd.vadd(
                                        _round_projection(T.simd.vld(ass[row, offset])),
                                        T.simd.vld(ape[offset]),
                                    ),
                                )
                        end = T.cast(Past[seq], "int64") + T.cast(Cu[seq + 1] - Cu[seq], "int64")
                        cache_row = T.cast(T.floormod(pos, block_size), "int32")
                        # Ring rows alias, so only the latest block_size tokens are stored.
                        # Paged positions do not alias. Block 0 is a real ring block and a paged skip.
                        if cache_mode == 2:
                            block_id = Table[seq]
                            if end - pos <= block_size:
                                T.copy(ak[row, :], StateOut[block_id, cache_row, channel : channel + 128])
                                T.copy(
                                    ass[row, :],
                                    StateOut[block_id, cache_row, width + channel : width + channel + 128],
                                )
                        else:
                            page = T.cast(pos // block_size, "int32")
                            block_id = Table[seq, page]
                            if block_id != 0:
                                T.copy(ak[row, :], StateOut[block_id, cache_row, channel : channel + 128])
                                T.copy(
                                    ass[row, :],
                                    StateOut[block_id, cache_row, width + channel : width + channel + 128],
                                )
                    T.copy(
                        ak[:count, :],
                        Qkv[first : first + count, channel : channel + 128],
                    )
                    T.copy(
                        ass[:count, :],
                        Qs[first : first + count, channel : channel + 128],
                    )
            # Rows not written above are copied from the input snapshot. New
            # tokens already have one writer in the Q producer; no cross-core Q reads.
            for it in T.serial((units + cores - 1) // cores):
                task = it * cores + bx
                if task < units:
                    flat = task // tiles
                    channel = task % tiles * 128
                    for batch in T.serial(ns):
                        end = T.cast(Past[batch], "int64") + T.cast(Cu[batch + 1] - Cu[batch], "int64")
                        if cache_mode == 2:
                            block_id = Table[batch]
                            local = flat
                            last = end - 1 - T.floormod(end - 1 - T.cast(local, "int64"), block_size)
                            untouched = last < T.cast(Past[batch], "int64") or last < 0
                        else:
                            page = flat // block_size
                            local = flat % block_size
                            block_id = Table[batch, page]
                            absolute = T.cast(page, "int64") * block_size + local
                            untouched = absolute < T.cast(Past[batch], "int64") or absolute >= end
                            untouched = block_id != 0 and untouched
                        if untouched:
                            T.copy(StateIn[block_id, local, channel : channel + 128], pk[0, :])
                            T.copy(
                                StateIn[block_id, local, width + channel : width + channel + 128],
                                ps[0, :],
                            )
                            T.copy(pk[0, :], StateOut[block_id, local, channel : channel + 128])
                            T.copy(
                                ps[0, :],
                                StateOut[block_id, local, width + channel : width + channel + 128],
                            )
            # Independent prefix queries avoid a global barrier in this kernel.
            # N=1 in the frozen performance set; large-N throughput is unmeasured.
            with T.SimtVF(threads=128):
                prefix = T.alloc_local((1,), "int32")
                for index in T.Parallel(ns + 1):
                    if index % cores == bx:
                        prefix[0] = 0
                        for j in T.serial(index):
                            prefix[0] += T.cast((Past[j] % ratio + Cu[j + 1] - Cu[j]) // ratio, "int32")
                        OutCu[index] = prefix[0]
                        if index < ns:
                            PastOut[index] = Past[index] + (Cu[index + 1] - Cu[index])

    return reduce_state_kernel


def pool(cfg):
    nt, ns, width, slots = cfg.tokens, cfg.sequences, cfg.width, cfg.slots
    dim, ratio, overlap, capacity = cfg.dim, cfg.ratio, cfg.overlap, cfg.capacity
    dc = 64
    dtiles = dim // dc
    tasks = capacity * dtiles
    blocks = cfg.pool_blocks
    block_size, cache_mode = cfg.block_size, cfg.cache_mode
    state_shape = (cfg.blocks, block_size, 2 * width)
    table_shape = (ns,) if cache_mode == 2 else (ns, cfg.pages)

    @T.prim_func
    def pool_kernel(
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int32"),
        StateIn: T.Tensor(state_shape, "float32"),
        Table: T.Tensor(table_shape, "int32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Out: T.Tensor((capacity, dim), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            keys = T.alloc_shared((slots, dc), "float32")
            scores = T.alloc_shared((slots, dc), "float32")
            numerator = T.alloc_shared((dc,), "float32")
            for it in T.serial((tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < tasks:
                    first = task // dtiles
                    dbase = task % dtiles * dc
                    if first < OutCu[ns]:
                        with T.SimdVF():
                            for q in T.serial(slots):
                                T.simd.vsts(keys[q, 0], T.simd.vdup(0.0, "float32"))
                        lo = T.alloc_var("int32")
                        hi = T.alloc_var("int32")
                        lo = 0
                        hi = ns
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if OutCu[mid + 1] <= first:
                                lo = mid + 1
                            else:
                                hi = mid
                        seq = lo
                        localgroup = first - OutCu[seq]
                        blockend = (T.cast(Past[seq], "int64") // ratio + 1 + T.cast(localgroup, "int64")) * ratio
                        absolute0 = blockend - slots
                        with T.SimdVF():
                            mask = T.simd.update_mask(dc)
                            minus_inf = T.simd.vdup(-T.infinity("float32"), "float32")
                            for q in T.serial(slots):
                                T.simd.vsts(scores[q, 0], minus_inf, mask, extent=dc)
                        for part in T.unroll(overlap):
                            qlo, qhi = part * ratio, (part + 1) * ratio
                            channel = dbase + part * dim
                            valid = T.max(T.cast(qlo, "int64"), -absolute0)
                            histend = T.min(T.cast(qhi, "int64"), T.cast(Past[seq], "int64") - absolute0)
                            if valid < histend:
                                # One token at a time: paged history crosses pages and ring history wraps.
                                for step in T.serial(ratio):
                                    if step < T.cast(histend - valid, "int32"):
                                        pos = absolute0 + valid + T.cast(step, "int64")
                                        q = T.cast(valid, "int32") + step
                                        cache_row = T.cast(T.floormod(pos, block_size), "int32")
                                        if cache_mode == 2:
                                            block_id = Table[seq]
                                        else:
                                            page = T.cast(pos // block_size, "int32")
                                            block_id = Table[seq, page]
                                        if cache_mode == 2 or block_id != 0:
                                            T.copy(
                                                StateIn[block_id, cache_row : cache_row + 1, channel : channel + dc],
                                                keys[q : q + 1, :],
                                            )
                                            T.copy(
                                                StateIn[
                                                    block_id,
                                                    cache_row : cache_row + 1,
                                                    width + channel : width + channel + dc,
                                                ],
                                                scores[q : q + 1, :],
                                            )
                            current = T.max(valid, T.cast(Past[seq], "int64") - absolute0)
                            if current < qhi:
                                begin = T.cast(current, "int32")
                                token = Cu[seq] + T.cast(absolute0 + current - T.cast(Past[seq], "int64"), "int32")
                                length = qhi - begin
                                T.copy(
                                    Qkv[token : token + length, channel : channel + dc],
                                    keys[begin:qhi, :],
                                )
                                T.copy(
                                    Qs[token : token + length, channel : channel + dc],
                                    scores[begin:qhi, :],
                                )
                        with T.SimdVF():
                            m = T.simd.alloc_local((1,), "float32")
                            z = T.simd.alloc_local((1,), "float32")
                            v = T.simd.alloc_local((1,), "float32")
                            m[0] = T.simd.vld(scores[0, 0])
                            for q in T.serial(1, slots):
                                m[0] = T.simd.vmax(m[0], T.simd.vld(scores[q, 0]))
                            z[0] = T.simd.vdup(0.0, "float32")
                            v[0] = T.simd.vdup(0.0, "float32")
                            for q in T.serial(slots):
                                weight = T.simd.vexp(T.simd.vsub(T.simd.vld(scores[q, 0]), m[0]))
                                z[0] = T.simd.vadd(z[0], weight)
                                v[0] = T.simd.vadd(v[0], T.simd.vmul(T.simd.vld(keys[q, 0]), weight))
                            T.simd.vsts(numerator[0], T.simd.vdiv(v[0], z[0], precision="exact"))
                        T.copy(numerator, Out[first, dbase : dbase + dc])

    return pool_kernel



def state_metadata_direct(cfg):
    nt, ns, width, ratio = (
        cfg.tokens,
        cfg.sequences,
        cfg.width,
        cfg.ratio,
    )
    tiles = width // 128
    block_size, cache_mode = cfg.block_size, cfg.cache_mode
    page_extent = 1 if cache_mode == 2 else cfg.pages
    units = page_extent * block_size * tiles
    cores = 56
    state_shape = (cfg.blocks, block_size, 2 * width)
    table_shape = (ns,) if cache_mode == 2 else (ns, cfg.pages)

    @T.prim_func
    def reduce_state_kernel(
        Pkv: T.Tensor((1, nt, width), "float32"),
        Ps: T.Tensor((1, nt, width), "float32"),
        Ape: T.Tensor((ratio, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int32"),
        StateIn: T.Tensor(state_shape, "float32"),
        Table: T.Tensor(table_shape, "int32"),
        StateOut: T.Tensor(state_shape, "float32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        PastOut: T.Tensor((ns,), "int32"),
    ):
        with T.Kernel(cores) as bx:
            key = T.alloc_shared((128,), "float32")
            score = T.alloc_shared((128,), "float32")
            ape = T.alloc_shared((128,), "float32")
            for it in T.serial((units + cores - 1) // cores):
                task = it * cores + bx
                if task < units:
                    flat = task // tiles
                    channel = task % tiles * 128
                    if cache_mode == 2:
                        local = flat
                    else:
                        page = flat // block_size
                        local = flat % block_size
                    for seq in T.serial(ns):
                        p = T.cast(Past[seq], "int64")
                        end = p + T.cast(Cu[seq + 1] - Cu[seq], "int64")
                        if cache_mode == 2:
                            block_id = Table[seq]
                            pos = end - 1 - T.floormod(end - 1 - T.cast(local, "int64"), block_size)
                            fresh = pos >= p and pos >= 0
                        else:
                            block_id = Table[seq, page]
                            pos = T.cast(page, "int64") * block_size + local
                            fresh = pos >= p and pos < end
                        if cache_mode == 2 or block_id != 0:
                            if fresh:
                                token = Cu[seq] + T.cast(pos - p, "int32")
                                T.copy(Pkv[0, token, channel : channel + 128], key)
                                T.copy(Ps[0, token, channel : channel + 128], score)
                                phase = T.cast(pos % ratio, "int32")
                                T.copy(Ape[phase, channel : channel + 128], ape)
                                with T.SimdVF():
                                    for chunk in T.unroll(2):
                                        off = chunk * 64
                                        T.simd.vsts(key[off], _round_projection(T.simd.vld(key[off])))
                                        T.simd.vsts(
                                            score[off],
                                            T.simd.vadd(_round_projection(T.simd.vld(score[off])), T.simd.vld(ape[off])),
                                        )
                            else:
                                T.copy(StateIn[block_id, local, channel : channel + 128], key)
                                T.copy(StateIn[block_id, local, width + channel : width + channel + 128], score)
                            T.copy(key, StateOut[block_id, local, channel : channel + 128])
                            T.copy(score, StateOut[block_id, local, width + channel : width + channel + 128])
            with T.SimtVF(threads=128):
                prefix = T.alloc_local((1,), "int32")
                for index in T.Parallel(ns + 1):
                    if index % cores == bx:
                        prefix[0] = 0
                        for j in T.serial(index):
                            prefix[0] += T.cast((Past[j] % ratio + Cu[j + 1] - Cu[j]) // ratio, "int32")
                        OutCu[index] = prefix[0]
                        if index < ns:
                            PastOut[index] = Past[index] + (Cu[index + 1] - Cu[index])

    return reduce_state_kernel



def pool_direct(cfg):
    nt, ns, width, slots = cfg.tokens, cfg.sequences, cfg.width, cfg.slots
    dim, ratio, overlap, capacity = cfg.dim, cfg.ratio, cfg.overlap, cfg.capacity
    dc = 64
    dtiles = dim // dc
    tasks = capacity * dtiles
    blocks = cfg.pool_blocks
    block_size, cache_mode = cfg.block_size, cfg.cache_mode
    state_shape = (cfg.blocks, block_size, 2 * width)
    table_shape = (ns,) if cache_mode == 2 else (ns, cfg.pages)

    @T.prim_func
    def pool_kernel(
        Qkv: T.Tensor((nt, width), "float32"),
        Qs: T.Tensor((nt, width), "float32"),
        Ape: T.Tensor((ratio, width), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int32"),
        StateIn: T.Tensor(state_shape, "float32"),
        Table: T.Tensor(table_shape, "int32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Out: T.Tensor((capacity, dim), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            keys = T.alloc_shared((slots, dc), "float32")
            scores = T.alloc_shared((slots, dc), "float32")
            ape = T.alloc_shared((ratio, dc), "float32")
            numerator = T.alloc_shared((dc,), "float32")
            for it in T.serial((tasks + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < tasks:
                    first = task // dtiles
                    dbase = task % dtiles * dc
                    if first < OutCu[ns]:
                        with T.SimdVF():
                            for q in T.serial(slots):
                                T.simd.vsts(keys[q, 0], T.simd.vdup(0.0, "float32"))
                        lo = T.alloc_var("int32")
                        hi = T.alloc_var("int32")
                        lo = 0
                        hi = ns
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if OutCu[mid + 1] <= first:
                                lo = mid + 1
                            else:
                                hi = mid
                        seq = lo
                        localgroup = first - OutCu[seq]
                        blockend = (T.cast(Past[seq], "int64") // ratio + 1 + T.cast(localgroup, "int64")) * ratio
                        absolute0 = blockend - slots
                        with T.SimdVF():
                            mask = T.simd.update_mask(dc)
                            minus_inf = T.simd.vdup(-T.infinity("float32"), "float32")
                            for q in T.serial(slots):
                                T.simd.vsts(scores[q, 0], minus_inf, mask, extent=dc)
                        for part in T.unroll(overlap):
                            qlo, qhi = part * ratio, (part + 1) * ratio
                            channel = dbase + part * dim
                            valid = T.max(T.cast(qlo, "int64"), -absolute0)
                            histend = T.min(T.cast(qhi, "int64"), T.cast(Past[seq], "int64") - absolute0)
                            if valid < histend:
                                # One token at a time: paged history crosses pages and ring history wraps.
                                for step in T.serial(ratio):
                                    if step < T.cast(histend - valid, "int32"):
                                        pos = absolute0 + valid + T.cast(step, "int64")
                                        q = T.cast(valid, "int32") + step
                                        cache_row = T.cast(T.floormod(pos, block_size), "int32")
                                        if cache_mode == 2:
                                            block_id = Table[seq]
                                        else:
                                            page = T.cast(pos // block_size, "int32")
                                            block_id = Table[seq, page]
                                        if cache_mode == 2 or block_id != 0:
                                            T.copy(
                                                StateIn[block_id, cache_row : cache_row + 1, channel : channel + dc],
                                                keys[q : q + 1, :],
                                            )
                                            T.copy(
                                                StateIn[
                                                    block_id,
                                                    cache_row : cache_row + 1,
                                                    width + channel : width + channel + dc,
                                                ],
                                                scores[q : q + 1, :],
                                            )
                            current = T.max(valid, T.cast(Past[seq], "int64") - absolute0)
                            if current < qhi:
                                begin = T.cast(current, "int32")
                                token = Cu[seq] + T.cast(absolute0 + current - T.cast(Past[seq], "int64"), "int32")
                                length = qhi - begin
                                T.copy(
                                    Qkv[token : token + length, channel : channel + dc],
                                    keys[begin:qhi, :],
                                )
                                T.copy(
                                    Qs[token : token + length, channel : channel + dc],
                                    scores[begin:qhi, :],
                                )
                                phase = begin % ratio
                                T.copy(
                                    Ape[phase : phase + length, channel : channel + dc],
                                    ape[:length, :],
                                )
                                with T.SimdVF():
                                    mask = T.simd.update_mask(dc)
                                    for row in T.serial(length):
                                        T.simd.vsts(
                                            keys[begin + row, 0],
                                            _round_projection(T.simd.vld(keys[begin + row, 0])),
                                            mask,
                                            extent=dc,
                                        )
                                        T.simd.vsts(
                                            scores[begin + row, 0],
                                            T.simd.vadd(
                                                _round_projection(T.simd.vld(scores[begin + row, 0])),
                                                T.simd.vld(ape[row, 0]),
                                            ),
                                            mask,
                                            extent=dc,
                                        )
                        with T.SimdVF():
                            m = T.simd.alloc_local((1,), "float32")
                            z = T.simd.alloc_local((1,), "float32")
                            v = T.simd.alloc_local((1,), "float32")
                            m[0] = T.simd.vld(scores[0, 0])
                            for q in T.serial(1, slots):
                                m[0] = T.simd.vmax(m[0], T.simd.vld(scores[q, 0]))
                            z[0] = T.simd.vdup(0.0, "float32")
                            v[0] = T.simd.vdup(0.0, "float32")
                            for q in T.serial(slots):
                                weight = T.simd.vexp(T.simd.vsub(T.simd.vld(scores[q, 0]), m[0]))
                                z[0] = T.simd.vadd(z[0], weight)
                                v[0] = T.simd.vadd(v[0], T.simd.vmul(T.simd.vld(keys[q, 0]), weight))
                            T.simd.vsts(numerator[0], T.simd.vdiv(v[0], z[0], precision="exact"))
                        T.copy(numerator, Out[first, dbase : dbase + dc])

    return pool_kernel


@T.macro
def _quantize_fp32(row, scratch):
    """Round a FP32 row through BF16 using vector conversion, not a scalar cast."""
    with T.SimdVF():
        mask = T.simd.pset(32)
        chunks = row.shape[0] // 64
        for chunk in T.serial(chunks):
            values = T.simd.vld(row[chunk * 64])
            T.simd.vsts(scratch[chunk * 64], T.simd.vcvt(values, "bfloat16"), mask, dist="PK_B32")
        T.simd.mem_bar("VST_VLD")
        for chunk in T.serial(chunks):
            values = T.simd.vcvt(T.simd.vld(scratch[chunk * 64], "UNPK_B16"), "float32")
            T.simd.vsts(row[chunk * 64], values, mask)


@T.macro
def _rms_norm_fp32(row, weights_ub, acc, eps):
    with T.SimdVF():
        mask = T.simd.pset(32)
        total = T.simd.alloc_local((1,), "float32")
        total[0] = T.simd.vdup(0.0, "float32")
        chunks = row.shape[0] // 64
        for chunk in T.serial(chunks):
            values = T.simd.vld(row[chunk * 64])
            total[0] = T.simd.vadd(total[0], T.simd.vmul(values, values, mask), mask)
        T.simd.vsts(acc[0], T.simd.vcadd(total[0], mask), mask, dist="ONEPT_B32")
        T.simd.mem_bar("VST_VLD")
        sum_sq = T.simd.vld(acc[0], "BRC_B32")
        mean = T.simd.vmuls(sum_sq, 1.0 / row.shape[0], mask)
        denom = T.simd.vsqrt(T.simd.vadds(mean, eps, mask), mask, precision="vsqrt_0ulp_ftz_false")
        scale = T.simd.vdiv(T.simd.vdup(1.0, "float32"), denom, mask, precision="exact")
        for chunk in T.serial(chunks):
            values = T.simd.vld(row[chunk * 64])
            weights = T.simd.vld(weights_ub[chunk * 64])
            T.simd.vsts(row[chunk * 64], T.simd.vmul(T.simd.vmul(values, scale, mask), weights, mask), mask)


@T.macro
def _store_bf16(row, dst):
    with T.SimdVF():
        mask = T.simd.pset(32)
        for chunk in T.serial(row.shape[0] // 64):
            values = T.simd.vld(row[chunk * 64])
            T.simd.vsts(dst[chunk * 64], T.simd.vcvt(values, "bfloat16"), mask, dist="PK_B32")


@T.macro
def _rotate_tail(row, cos_table, sin_table, position):
    pairs = cos_table.shape[1]
    offset = row.shape[0] - 2 * pairs
    if position >= 0 and position < cos_table.shape[0]:
        for pair in T.serial(pairs):
            real = row[offset + pair * 2]
            imag = row[offset + pair * 2 + 1]
            cos = cos_table[position, pair]
            sin = sin_table[position, pair]
            row[offset + pair * 2] = real * cos - imag * sin
            row[offset + pair * 2 + 1] = real * sin + imag * cos
    else:
        # Emit the bounds check even when compiling on a host without an NPU.
        T.call_intrin("void", Op.get("tl.device_assert_with_msg"), T.bool(False), "Compressor freqs_cis does not cover the RoPE position")


def postprocess(cfg):
    """Normalize pooled rows and the high half of the projection.

    The high half is the per-token raw KV. Both paths round FP32 to BF16
    before RMSNorm. Compressed RoPE uses the window start. Raw RoPE uses the
    token position ``start_pos + offset``.
    """
    nt, capacity, dim, width, ns = cfg.tokens, cfg.capacity, cfg.dim, cfg.width, cfg.sequences
    rope, rd, ratio = cfg.rope, cfg.rope_head_dim, cfg.ratio
    pairs, freq_len = rd // 2, cfg.freq_len
    blocks = min(56, nt)
    if not rope:

        @T.prim_func
        def norm_kernel(
            Qkv: T.Tensor((nt, width), "float32"),
            Cmp: T.Tensor((capacity, dim), "float32"),
            Weight: T.Tensor((dim,), "float32"),
            OutCu: T.Tensor((ns + 1,), "int32"),
            Raw: T.Tensor((nt, dim), "bfloat16"),
            Y: T.Tensor((capacity, dim), "bfloat16"),
            eps: T.float32,
        ):
            with T.Kernel(blocks) as bx:
                row = T.alloc_shared((dim,), "float32")
                rounded = T.alloc_shared((dim,), "bfloat16")
                acc = T.alloc_shared((1,), "float32")
                weights_ub = T.alloc_shared((dim,), "float32")
                T.copy(Weight, weights_ub)
                for it in T.serial((nt + blocks - 1) // blocks):
                    task = it * blocks + bx
                    if task < nt:
                        T.copy(Qkv[task, dim:], row)
                        _quantize_fp32(row, rounded)
                        _rms_norm_fp32(row, weights_ub, acc, eps)
                        _store_bf16(row, rounded)
                        T.copy(rounded, Raw[task, :])
                    if task < capacity:
                        if task < OutCu[ns]:
                            T.copy(Cmp[task, :], row)
                            _quantize_fp32(row, rounded)
                            _rms_norm_fp32(row, weights_ub, acc, eps)
                            _store_bf16(row, rounded)
                            T.copy(rounded, Y[task, :])

        return norm_kernel

    @T.prim_func
    def post_kernel(
        Qkv: T.Tensor((nt, width), "float32"),
        Cmp: T.Tensor((capacity, dim), "float32"),
        Weight: T.Tensor((dim,), "float32"),
        Cu: T.Tensor((ns + 1,), "int32"),
        OutCu: T.Tensor((ns + 1,), "int32"),
        Past: T.Tensor((ns,), "int32"),
        Cos: T.Tensor((freq_len, pairs), "float32"),
        Sin: T.Tensor((freq_len, pairs), "float32"),
        Raw: T.Tensor((nt, dim), "bfloat16"),
        Y: T.Tensor((capacity, dim), "bfloat16"),
        eps: T.float32,
    ):
        with T.Kernel(blocks) as bx:
            row = T.alloc_shared((dim,), "float32")
            rounded = T.alloc_shared((dim,), "bfloat16")
            acc = T.alloc_shared((1,), "float32")
            weights_ub = T.alloc_shared((dim,), "float32")
            T.copy(Weight, weights_ub)
            for it in T.serial((nt + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < nt:
                    T.copy(Qkv[task, dim:], row)
                    _quantize_fp32(row, rounded)
                    _rms_norm_fp32(row, weights_ub, acc, eps)
                    _quantize_fp32(row, rounded)
                    lo = T.alloc_var("int32")
                    hi = T.alloc_var("int32")
                    lo = 0
                    hi = ns
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if Cu[mid + 1] <= task:
                            lo = mid + 1
                        else:
                            hi = mid
                    seq = lo
                    freq_row = T.cast(Past[seq], "int64") + T.cast(task - Cu[seq], "int64")
                    _rotate_tail(row, Cos, Sin, freq_row)
                    _store_bf16(row, rounded)
                    T.copy(rounded, Raw[task, :])
                if task < capacity:
                    if task < OutCu[ns]:
                        T.copy(Cmp[task, :], row)
                        _quantize_fp32(row, rounded)
                        _rms_norm_fp32(row, weights_ub, acc, eps)
                        _quantize_fp32(row, rounded)
                        lo = T.alloc_var("int32")
                        hi = T.alloc_var("int32")
                        lo = 0
                        hi = ns
                        while lo < hi:
                            mid = (lo + hi) // 2
                            if OutCu[mid + 1] <= task:
                                lo = mid + 1
                            else:
                                hi = mid
                        seq = lo
                        local = task - OutCu[seq]
                        freq_row = (T.cast(Past[seq], "int64") // ratio + T.cast(local, "int64")) * ratio
                        _rotate_tail(row, Cos, Sin, freq_row)
                        _store_bf16(row, rounded)
                        T.copy(rounded, Y[task, :])

    return post_kernel


def programs(cfg):
    if cfg.splits == 1:
        kernels = {
            "projection": projection(cfg),
            "reduce_state": state_metadata_direct(cfg),
            "pool": pool_direct(cfg),
        }
    else:
        kernels = {
            "projection": projection(cfg),
            "reduce_state": reduce_state_metadata(cfg),
            "pool": pool(cfg),
        }
    if cfg.norm:
        kernels["post"] = postprocess(cfg)
    return kernels
