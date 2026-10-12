# DSA MXFP8 单算子完整测试

测试对象为 `vllm_ascend/attention/kv_quant_sparse_attn_triton_optimize.py`。
仅接受 `[pages,128,1,640]` packed MXFP8 cache；Q、RoPE、反量化中间值及输出仍使用 BF16。
已有 BF16 cache 模式由 `dsa_v1.py` 分流到原始 `kv_quant_sparse_attn_triton.py`，不进入新算子。

## 测试矩阵

每一行都覆盖 SWA-only / C4 / C128，以及 HiF8 开启 / 关闭。

| 类别 | 输入 | case 数 |
| --- | --- | ---: |
| 长上下文 decode | KV 长度 65536、131072；B=1,2,3,4,7,8,11,16；每请求 Q=1,2,3 | 288 |
| 等长 prefill | 每请求 4096 个 query；B=1,2,3,4,7,8,11,16 | 48 |
| 变长 prefill | `[2335,4091,4558,1039,1001,78]`、逆序列表、带不同前缀的该列表 | 18 |
| 变长 decode | B=3,7；Q=1,3；不同请求的 KV 长度分别跨窗口/压缩边界 | 24 |
| 边界 decode | 长度 1,2,3,4,127,128,129,511,512,513；B=3 | 60 |
| 合计 | 每 case 包含 eager 和修改输入后的图 replay | 438 |

Q=2 表示一个请求同时验证两行 query；Q=3 额外覆盖 `num_speculative_tokens=2`
时的主 token 加两个草稿 token。这里的 64K/128K 是算子看到的 KV 上下文长度，
不是完整服务连续生成 64K/128K 个 token。

带前缀的变长 prefill 使用前缀长度 `[65536,127,128,4096,0,130994]`，
最终 KV 长度为 `[67871,4218,4686,5135,1001,131072]`。
每条请求有独立且随机打乱的物理页映射；参考实现用实际 `cu_seqlens_q` 定位请求。

额外回归套件 `test_dsa_hif8_optimize.py` 包括：

- HiF8 FP32 舍入边界、全部有限 BF16 输入的快速量化路径。
- BF16/错误布局 cache 拒绝，uint8/int8/float8 三种字节存储视图一致。
- BN=32/64/128、显式/自动 split-KV、head 尾块、输出缓冲区。
- P/KV 独立开关及非默认 P/SWA/CMP scale。
- 稀疏索引乱序、空洞、未来位置、无 compressed token、含 NaN 的无效尾行。
- 小 batch SWA 编译、空请求 graph replay、动态长度和索引更新。

## 精度校验

HiF8 关闭时，Q 不做 HiF8，compressed KV 不做 FP4，KV/P 不做 HiF8。
两端共用 `kv_compress_epilog` 写出的同一份 MXFP8 cache，直接比较
`torch.ops._C_ascend.npu_kv_quant_sparse_attn_sharedkv`。

HiF8 开启时，Q 使用 scale=8；compressed KV 先做 block16/E4M3 scale 的 FP4，
再写 MXFP8；读入后 SWA/CMP 分别使用 HiF8 scale=8/1，P 使用 scale=1。
参考是独立的 CPU PyTorch online softmax，实现相同 tile 顺序和 split 分区，
不把 HiF8 结果与不做 HiF8 的 Ascend C 结果强行等同。
参考侧仅 exp 用 FP64 求值后舍入回 FP32，避免 CPU FP32 exp 的 1 ULP 误差
跨越 HiF8 舍入边界；score、PV 和累计仍采用原来的 FP32 运算。
额外回归覆盖四种 P scale 下的舍入中点及相邻 FP32 输入。

所有输出元素都校验，无抽样。服务 adapter 保留现有 `split_kv=1` 设置；
矩阵同时测试算子的自动分区，自动分区数大于 1 时额外完整验证显式 `split_kv=1`。
固定验收阈值：

| 项目 | HiF8 开启 vs CPU | HiF8 关闭 vs Ascend C |
| --- | ---: | ---: |
| 全局相对 RMS | ≤0.001 | ≤0.008 |
| 最差 query/head 相对 RMS | ≤0.01 | ≤0.02 |
| 逐元素 | `abs_error <= 0.0025 + 0.02*abs(reference)` | 同左 |

同时拒绝 NaN/Inf，记录 max_abs、MAE、cosine 及实际校验元素数。
每个 case 在图捕获后修改 Q、sink、页表、有效长度和稀疏索引；
变长 prefill 还修改 query 边界，然后重新生成参考值验证 replay。
这些是预先设定的验收标准；实际通过状态以本次运行产物为准。

## 运行

在 Ascend 950 的 CANN/torch_npu/Triton 环境中运行，先用 `npu-smi info`
确认选中的物理卡空闲。以下以物理卡 1 为例；不要占用其他任务正在使用的卡。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cd /mnt/share/t00970481/vllm-ascend
export ASCEND_RT_VISIBLE_DEVICES=1
export ASCEND_CUSTOM_OPP_PATH="$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$PWD:$PYTHONPATH"
export OMP_NUM_THREADS=8
python tests/e2e/pull_request/one_card/run_dsa_mxfp8_matrix.py \
  --output /mnt/share/t00970481/dsa-mxfp8-full-results
```

默认执行回归套件和 438 个矩阵 case，共 439 个独立进程任务。
大 prefill 的全量 CPU 参考开销较大；runner 默认每个任务超时两小时，
可以用 `--timeout` 调整。超时或失败即停止后续 NPU 任务，不掩盖失败继续运行。

```bash
# 不需 torch/NPU：列出完整清单。
python tests/e2e/pull_request/one_card/run_dsa_mxfp8_matrix.py --list

# 定位一个子集；报告会标为 partial，不能代替全矩阵通过。
python tests/e2e/pull_request/one_card/run_dsa_mxfp8_matrix.py \
  --case 'decode-l131072-b7-*' --skip-regressions --output /tmp/dsa-b7

# 相同源码和清单可断点续跑，只复用已有成功任务。
python tests/e2e/pull_request/one_card/run_dsa_mxfp8_matrix.py \
  --output /mnt/share/t00970481/dsa-mxfp8-full-results --resume

# 或使用 pytest 执行矩阵。
pytest --confcutdir=tests/e2e/pull_request/one_card -sv \
  tests/e2e/pull_request/one_card/test_dsa_mxfp8_matrix.py

# CPU 清单完整性检查。
python tests/ut/attention/test_dsa_mxfp8_matrix_spec.py

# 环境具备项目 UT 依赖时，检查模型路由及 BF16 兼容分流。
pytest -sv tests/ut/attention/test_dsa_mxfp8_hif8.py \
  tests/ut/attention/test_dsa_bf16_sim.py tests/ut/attention/test_dsa_kv_hif8_scales.py
```

输出目录保存 manifest、源码 SHA256、每个 case 的 log/JSON/status 及 `summary.json`。
只有 `full_matrix=true`、`completed=true`、`passed=true` 且全部 439 个任务成功，
才表示全矩阵完成。源码变化后应换输出目录，避免复用旧结果。


## 已发现的原生对照限制

长上下文 C4 的人工稀疏 padding 诊断：从正常 512 个有效索引改为 256 个有效索引
加 256 个 `-1` 后，原生输出相对 CPU 参考 RMS 约 0.268；同一输入 Triton eager
和 graph replay 相对参考 RMS 约 0.0001。该差异独立保留在本次诊断日志中。
主矩阵的 native 对照保留 indexer 的有效项数 `min(512, causal_compressed_length)`，
改变实际索引内容；任意空洞和未来索引由回归套件对 CPU 参考验证，不把原生的这个差异
用放宽阈值隐藏。

尾块回归也覆盖 `BN=128/BM=32/H=63` 的 P-only HiF8：对 P 的 `[0,1]` 范围采用
等价的正数舍入，避免不必要的 sign/abs/saturation 临时张量造成 UB 溢出。
该路径仍检查舍入边界；`P_SCALE<1` 继续走通用量化函数。


## 动态 T/B 编译缓存回归

`test_dsa_dynamic_shapes.py` 针对 Triton-Ascend 3.2 的 JIT binder 验证：
`T/B` 数值变化时，signature、constexpr、specialization attributes 和缓存键都保持一致；
改变 `BM` 则必须产生不同缓存键。主核和 split-KV 合并核都覆盖。
离线编译覆盖 SWA/C4/C128、decode/prefill、HiF8 开关、split/merge，
以及服务使用的 `BM=64/BN=64`、`BM=32/BN=128`。不分配 NPU 张量、不启动 kernel。

```bash
# 需要容器内的 Triton-Ascend/CANN 编译环境；默认目标 Ascend950DT_9574。
pytest --confcutdir=tests/e2e/pull_request/one_card -q \
  tests/e2e/pull_request/one_card/test_dsa_dynamic_shapes.py -k 'binder or compile'

# 仅在空闲卡运行；将 <idle-card> 替换成已核实的空卡。
ASCEND_RT_VISIBLE_DEVICES=<idle-card> pytest \
  --confcutdir=tests/e2e/pull_request/one_card -q \
  tests/e2e/pull_request/one_card/test_dsa_dynamic_shapes.py -k npu
```

NPU 回归有 36 组（3 种压缩率 × decode/MTP2/变长 prefill × HiF8 开关 × split 1/2），
每组顺序测试 batch 1、2、3、4、7、8、11、16，并检查真实 JIT 缓存不增加。
固定分块参数及 block-table stride，隔离 T/B 的影响；HiF8 关闭时对照 Ascend C，
开启时对照已有 CPU online reference，最后改变 Q 验证固定形状的 graph replay。
这不代表图回放支持改变 T/B；也不消除 BM/BN/TPS 等其他 constexpr 引起的版本变化。
离线编译通过不等于上述 NPU 精度/图回放测试通过。
