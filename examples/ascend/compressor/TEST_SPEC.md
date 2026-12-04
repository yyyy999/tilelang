# Compressor 后向测试规格

本规格包含原计算契约的 packed 调用，以及单序列 dense 快速路径。代码提交 `015264a0`。入口是 `examples/ascend/compressor/compressor_bwd.py` 的 `compressor_bwd`。`seqused`、`start_pos` 和 FP16 仍不纳入契约。

## 1. 算子

单次启动计算压缩池化的后向，返回 `d_x`、`d_wkv`、`d_wgate`、`d_ape`。池化反传在 AIV 上以 FP32 计算，投影梯度以 BF16 写入，Cube 内部用 FP32 累加。`softmax` 已经包含 APE。

每条序列从自己的 token 0 独立分组。`M = Σ floor(Lᵢ / r)`，`Lᵢ` 是第 `i` 条序列的长度，允许不被 `r` 整除。未参与完整窗口的 token，`d_x` 对应行为 0。`M=0` 时四路梯度按各自形状和类型返回全零。

`c=1` 时窗口是当前组的 `r` 行。`c=2` 时窗口交错：偶数行来自上一组对应 token 的前 `D` 个通道，奇数行来自当前组对应 token 的后 `D` 个通道。每条序列第一组的偶数行无效，对应 `softmax=0`、`kv=0`。

## 2. 环境配置

| 项目 | 要求 |
| --- | --- |
| 设备 | 昇腾 950。已有性能记录使用 28 AIC，BF16 Cube 峰值 378 TFLOPS |
| 代码 | `compressor_bwd`，提交 `015264a0` 及之后包含该提交的版本 |
| 运行时 | 能 `import tilelang`、`torch`、`torch_npu` 的 CANN 环境 |
| 计时 | `msprof` 设备时间。普通用例 warmup 10、repeat 20 |

已测性能都是 `d_cmp` 为 BF16 的结果。`d_cmp` 为 FP32 的性能还没有测过，不写入基线。编译日志里的 Z3 unsat 回退出现不算失败。

## 3. 测试算子规格

### 3.1 构建 kernel

契约内的静态取值只覆盖下表。`cD = c × D` 必须能被 256 整除，所以 `(c,D)=(1,128)` 不在范围内。

| 变量 | 含义 | 数值 | 变化规则 |
| --- | --- | --- | --- |
| `N` | 独立序列数 | 动态，`[1,4096]`，且 `N ≤ T` | 每段长度必须为正，因此 `N ≤ T`。路由段数上限 8192，一段序列最多占一个窗口段加一个尾段 |
| `T` | 输入 token 总数 | 动态，`[1,131072]` | 允许 `Lᵢ` 不被 `r` 整除。改变 token 数会重新编译 |
| `H` | 输入通道数 | Flash `4096`，Pro `7168` | 静态，只取这两档 |
| `D` | 压缩输出通道数 | 主注意力 `512`，Indexer `128` | 静态，只取这两档 |
| `r` | 压缩率 | `4` 或 `128` | 静态。场景外的其他压缩率不在本规格内 |
| `c` | 投影宽度系数 | `1` 或 `2` | 投影宽度 `cD`，窗口行数 `c×r` |
| 场景 | `(c,r,D)` | C4A `(2,4,512)`，C4Li `(2,4,128)`，C128A `(1,128,512)` | 三组都覆盖 Flash 和 Pro |
| `M` | 实际压缩窗口数 | `Σ floor(Lᵢ/r)` | packed 由 `cu_seqlens` 推导；dense 单序列为 `S/r`。允许 `M=0` |
| 布局 | packed 或 dense | packed：`x` 为 `[T,H]` 并带两套边界。dense：仅 C4A、C4Li，`N=1`，`x` 为 `[1,S,H]`，`S % 128 == 0`，不传 `cu_seqlens` 和 `out_cu_seqlens` | 两种布局各编一套 kernel。C128A 只有 packed |
| `d_cmp` 类型 | 上游梯度 | FP32 | 兼容 BF16。两种类型各编一套 kernel。FP32 性能未测 |

### 3.2 使用 kernel

`W = c × r`。packed 与 dense 共用权重、梯度和窗口张量；差在 `x` 的形状和是否传边界。

| 变量 | 输入/输出 | 形状 | 类型 |
| --- | --- | --- | --- |
| `x` | 输入 | packed `[T,H]`；dense `[1,S,H]`，此时 `T=S` | BF16 |
| `wkv` | 输入 | `[cD,H]` | BF16 |
| `wgate` | 输入 | `[cD,H]` | BF16 |
| `cu_seqlens` | 输入 | packed 必填，`[N+1]`，首项 0，末项 `T`。dense 不传 | INT32 |
| `out_cu_seqlens` | 输入 | packed 必填，`[N+1]`，首项 0，末项 `M`。没有完整窗口的序列，相邻边界相等。dense 不传 | INT32 |
| `d_cmp` | 输入 | `[M,D]` | FP32，兼容 BF16 |
| `softmax` | 输入 | `[M,W,D]` | FP32 |
| `kv` | 输入 | `[M,W,D]`。`c=2` 时与 `softmax` 一样按上一组、当前组交错 | FP32 |
| `d_x` | 输出 | 与 `x` 相同 | BF16 |
| `d_wkv` | 输出 | `[cD,H]` | BF16 |
| `d_wgate` | 输出 | `[cD,H]` | BF16 |
| `d_ape` | 输出 | `[r,cD]` | FP32 |

dense 只在 C4A、C4Li 且 `S % 128 == 0` 时成立。`S % 4096 == 0` 为 4 个 row phase，`S % 2048 == 0` 但不是 4096 的倍数为 2 个 phase；每个 phase 的 tile 数少于 AIC 数时退回单段。C128A、多序列和长度不被 `r` 整除的尾段仍走 packed。

不纳入本规格的实现参数：

- `seqused`、`start_pos`。不传时按整段长度分组，APE 从 0 计。dense 路径也不能带这两个参数。
- `x` 为 FP16，以及 `r` 取 4、128 以外的值。

`d_cmp` 为 FP32 时，scatter 直接按 FP32 读入。为 BF16 时，先转成 FP32 再算。只有 dense、`x` 为 BF16、`d_cmp` 为 FP32，且 `(T,H,D,cube_blocks)=(8192,4096,512,28)` 时，两个 AIV 各算一半通道。这条路径的性能还没有测过。

## 4. 验收标准

| 维度 | 要求 |
| --- | --- |
| 正确性 | 与 `reference.py` 的 `backward_rounded` 比较，门槛与 ops-transformer `compressor_grad` 相同。`d_x`、`d_wkv`、`d_wgate` 按 BF16：`rtol=0.0078125`、`atol=0.0001`。`d_ape` 按 FP32：`rtol=0.005`、`atol=0.000025`。至少 99.5% 的元素通过 `isclose`；未通过的点归一化相对误差必须小于 10；对不上的 NaN 或 Inf 判失败。未参加完整窗口的 `d_x` 为精确 0。同一输入再跑一次，四个输出逐元素相同。入口是 `test_compressor_bwd.py` |
| 形状与类型 | 与第 3.2 节一致。`M=0` 返回四路全零 |
| 契约范围 | 验收第 3 节的三组场景、packed 调用、dense 单序列，以及 FP32 `d_cmp`。`seqused`、`start_pos`、FP16 不作为通过条件 |
| 性能 | 用 msprof。`FLOPs = 8 * T * c * D * H`，`TFLOPS = FLOPs / (msprof_us * 1e6)`，28 AIC 时 `MFU = 100 * TFLOPS / 378`。packed 与 dense 分开记录。FP32 `d_cmp` 测完后再写基线 |
| 已有记录 | BF16 `d_cmp`、28 AIC 的 8 条自测见下表。FP32 `d_cmp` 尚未测 |
| 编译 | 新的编译签名单独记录耗时。Z3 unsat 回退不算失败。编译失败或运行报错判失败 |

自测条件：`d_cmp` 为 BF16，`cube_blocks=28`，峰值 378 TFLOPS，msprof，warmup 10、repeat 20。`effective_mfu_pct` 与 `mfu_pct` 相同。

| 用例 | 布局 | N | T | H | D | c | r | msprof µs | TFLOPS | MFU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flash-c4a-dense-t8192` | dense | 1 | 8192 | 4096 | 512 | 2 | 4 | 824.60 | 333.35 | 88.19% |
| `flash-c4a-dense-t32768` | dense | 1 | 32768 | 4096 | 512 | 2 | 4 | 3189.30 | 344.75 | 91.20% |
| `pro-c4a-dense-t8192` | dense | 1 | 8192 | 7168 | 512 | 2 | 4 | 1326.33 | 362.68 | 95.95% |
| `flash-c4li-dense-t8192` | dense | 1 | 8192 | 4096 | 128 | 2 | 4 | 290.35 | 236.68 | 62.61% |
| `flash-c4a-dense-t384` | dense，单段 | 1 | 384 | 4096 | 512 | 2 | 4 | 85.74 | 150.28 | 39.76% |
| `flash-c128a-dense-t8192` | `[1,S,H]`，非 dense 快速路径 | 1 | 8192 | 4096 | 512 | 1 | 128 | 1770.52 | 77.63 | 20.54% |
| `flash-c4a-dense-t8196` | 未对齐，单段 | 1 | 8196 | 4096 | 512 | 2 | 4 | 1022.75 | 268.90 | 71.14% |
| `flash-c4a-packed-n4-equal` | packed，4 条等长 | 4 | 8192 | 4096 | 512 | 2 | 4 | 989.66 | 277.75 | 73.48% |
