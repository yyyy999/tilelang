"""Host layout for compressor state caches.

cache_mode 2 is a ring. cache_mode 1 is paged and is used when the ring required
by this chunk would exceed the 1024-row block limit. In paged mode, block id 0
is the skip sentinel and real blocks are numbered from 1. In ring mode, block id
0 is a valid physical block. The cache's last dimension stores kv and score
back to back.
"""

from dataclasses import dataclass

import torch

RING = 2
PAGED = 1
RING_LIMIT = 1024


@dataclass(frozen=True)
class CachePlan:
    cache_mode: int
    block_size: int
    blocks: int
    pages: int
    table: torch.Tensor


def _align128(value):
    return max(128, ((int(value) + 127) // 128) * 128)


def plan_cache(past, lengths, overlap, ratio, cache_mode=None):
    """Choose a ring, or a 128-row paged cache when that ring does not fit.

    The ring must hold this chunk and the overlap lookback:
    ``overlap * ratio + max(length) - 1``, then rounded up to a multiple of 128
    and at least 128. An explicit ``cache_mode=2`` keeps that ring even when it
    is larger than 1024. Paged mode addresses absolute positions, so a past
    length above int32 is rejected there; a short chunk with a huge past stays
    on the ring.
    """
    past = [int(p) for p in past]
    lengths = [int(n) for n in lengths]
    if len(past) != len(lengths) or len(past) == 0:
        raise ValueError("past and lengths must describe the same nonempty batch")
    if any(p < 0 or n < 0 for p, n in zip(past, lengths)):
        raise ValueError("past and lengths must be nonnegative")
    if cache_mode not in (None, RING, PAGED):
        raise ValueError("cache_mode must be 1 (paged), 2 (ring), or omitted")
    needed = overlap * ratio + max(lengths) - 1
    ring_size = _align128(max(needed, overlap * ratio))
    if cache_mode is None:
        cache_mode = RING if ring_size <= RING_LIMIT else PAGED
    sequences = len(past)
    if cache_mode == RING:
        table = torch.arange(sequences, dtype=torch.int32)
        return CachePlan(RING, ring_size, sequences, 1, table)
    max_end = max(p + n for p, n in zip(past, lengths))
    if max_end > 2**31 - 1:
        raise ValueError("paged cache cannot address int64 history above int32; use cache_mode=2")
    block_size = 128
    pages = max(1, (max_end + block_size - 1) // block_size)
    blocks = 1 + sequences * pages
    table = torch.arange(1, blocks, dtype=torch.int32).reshape(sequences, pages)
    return CachePlan(PAGED, block_size, blocks, pages, table)


def locate(table, cache_mode, block_size, seq, pos):
    """Return ``(block, row)`` for one absolute token."""
    pos = int(pos)
    if pos < 0:
        raise ValueError("cache position must be nonnegative")
    if cache_mode == RING:
        return int(table[seq]), pos % int(block_size)
    page, row = divmod(pos, int(block_size))
    return int(table[seq, page]), row


def iter_mapped(table, block_size):
    """Yield ``(block, row, seq, page)`` for mapped rows.

    Ring tables are rank 1 and block 0 is valid. Paged tables are rank 2 and
    block 0 is the skip sentinel.
    """
    block_size = int(block_size)
    if table.ndim == 1:
        for seq in range(int(table.shape[0])):
            block = int(table[seq])
            if block < 0:
                continue
            for row in range(block_size):
                yield block, row, seq, 0
    elif table.ndim == 2:
        for seq in range(int(table.shape[0])):
            for page in range(int(table.shape[1])):
                block = int(table[seq, page])
                if block <= 0:
                    continue
                for row in range(block_size):
                    yield block, row, seq, page
    else:
        raise ValueError("state_block_table must have shape [N] or [N, pages]")


def position_written(cache_mode, block_size, past, end, row, page=0):
    """Whether this physical row receives a new token on this call.

    A ring keeps only the latest token for each residue. Paged rows store the
    absolute position ``page * block_size + row``.
    """
    past = int(past)
    end = int(end)
    block_size = int(block_size)
    if cache_mode == RING:
        last = end - 1 - (end - 1 - int(row)) % block_size
        return last >= past and last >= 0
    absolute = int(page) * block_size + int(row)
    return past <= absolute < end


def gather_mapped(cache, table):
    """Stack mapped physical rows. The sentinel block is left out."""
    pairs = [(block, row) for block, row, _, _ in iter_mapped(table, cache.shape[1])]
    if not pairs:
        return cache.new_empty((0, cache.shape[2]))
    blocks = torch.tensor([block for block, _ in pairs], dtype=torch.long)
    rows = torch.tensor([row for _, row in pairs], dtype=torch.long)
    return cache[blocks, rows]
