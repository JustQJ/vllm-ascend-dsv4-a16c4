# DeepSeek-V4 C4A8 BF16 cache 精度仿真

本功能用于 A5 上分离量化误差：SWA KV 写入前做 HiF8(8.0) round-trip，
压缩 KV 沿用 FP4 round-trip，二者存为 BF16。attention 读出压缩 KV 后，
再做 HiF8(1.0) round-trip，以模拟 FP4 反量化后转 HiF8 参与 QK/PV 计算。
这一步不受 P 量化开关影响，SWA KV 不重复转换；全程不叠加 MXFP8。
它是精度实验，不提供 KV 显存压缩收益。
每个 token 的 cache 从 640 字节增加到 1024 字节。

## 开关与数据流

- `VLLM_ASCEND_KV_CACHE_BF16_SIM=1` 开启仿真，默认 `0`。
- `enable_dsa_triton_decode`、`enable_dsa_triton_prefill`、
  `enable_dsa_triton_decode_c128`、`enable_dsa_triton_prefill_c128` 必须全部为 `true`。
- 禁止同时开启旧的 `VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE` 路由。
- `enable_q_pseudo_quant_swa` 默认 `false`，控制纯 SWA 层的 Q HiF8；
  它与 BF16 总开关正交，也可在旧 packed 模式单独启用。
- c4/c128 的 Q 与 KV 量化开关保持原语义，完整 C4A8 实验需显式开启。
- `VLLM_ASCEND_DSA_TRITON_HIF8_SCALE` 控制 P scale，默认 `8.0`；
  `VLLM_ASCEND_DSA_TRITON_P_HIF8=0` 可旁路两支 P 量化做消融。

SWA 与压缩 cache 都使用 `[num_blocks, block_size, 1, 512]` BF16，
通道顺序为 nope 448 + rope 64。Indexer cache 保留既有量化格式。
即使 indexer 修改了共享的 cache dtype 配置，两个 attention cache spec
也会明确选择 BF16。

纯 SWA、c4、c128 的 prefill/decode 均走 Triton。开启 HiF8 时先计算
SWA、压缩 token 与 sink 的联合 rowmax，再在固定 rowmax 下量化两支 P。
sink 项不量化，分母使用量化后的 P 与 sink 项之和。

## A5 scatter 兼容性

测试环境的 CANN 9.1 A5 自定义算子库不包含 `aclnnScatterNdUpdateV2`。
BF16 分支因此使用已有的 `torch_npu.npu_scatter_nd_update_`，
将 flat slot 变为 `[tokens, 1]` 索引，写入 `[slots, 512]` cache 视图。
负 slot 必须跳过，不能绕回最后一行。诊断用例覆盖该行为。
packed 模式继续调用原 `kv_compress_epilog`。

## 验证命令

从 editable 安装的仓库目录执行，先选择已经确认空闲的卡：

```bash
git show daf109e72020e60f2b9ddac6f9b6827cd7981b84:vllm_ascend/attention/kv_quant_sparse_attn_triton.py \
  > /tmp/dsa_baseline_kernel.py
ASCEND_RT_VISIBLE_DEVICES=0 python tests/e2e/pull_request/one_card/diag_triton_vs_ref.py \
  --baseline /tmp/dsa_baseline_kernel.py --output /tmp/dsa_bf16_diag.json
pytest -q tests/ut/attention/test_dsa_bf16_sim.py
```

诊断先执行 18 组 packed 逐 bit 回归，再执行 BF16 对拍：
三种 ratio × decode/MTP/prefill × P 量化开关 × scale 8/1/0.5。
参考在 CPU 上用 FP32 全量计算；覆盖乱序页表、负 sparse index、因果过滤、
带前缀的异长 prefill、sink、MTP 和动态长度图重放。
平均绝对误差门槛为 `1e-3`，并检查有限值及最大误差。

真实权重冒烟脚本：

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
  bash tests/e2e/pull_request/one_card/serve_dsa_bf16_sim.sh
```

脚本沿用用户环境的模型路径，使用 DP4/EP、MTP、FULL_DECODE_ONLY，
在 `127.0.0.1:19001` 提供服务，限制上下文 8192、并发 4。
其容量设置用于验证，不代表 128K/高并发已通过。

## 精度结论边界

kernel 对拍验证实现符合给定 HiF8/FP4 数学规则，不能代替模型精度评估。
正式精度结论仍需完整 AIME2024、端到端 P scale sweep、纯 SWA Q 开关消融，
以及与同工作负载基线比较 MTP acceptance。短请求不能证明 acceptance ≥99%。
packed 基线也不是纯 BF16：它仍包含已有的 FP4、MXFP8 与 HiF8 误差。

## 2026-09-30 初版实测记录（提交 de6bbdf4）

环境：107 / tp_a8c4_csa，950DT，CANN 9.1，torch_npu 2.10，
基础提交 `daf109e72020e60f2b9ddac6f9b6827cd7981b84`。

- NPU 诊断 76 项通过：18 项 packed bit-exact 回归、54 项 BF16 对拍、
  3 项动态长度 ACL 图重放、1 项 scatter 负 slot 检查。
- 对拍最大平均绝对误差 `1.1920928955078125e-7`，
  最大逐元素绝对误差 `0.000244140625`。
- 新增及相关单元测试共 54 项通过。
- DeepSeek-V4-Flash 真实权重 DP4/EP + MTP + ACL 图服务：五类请求成功，
  包含算术、中文、代码、逻辑、1937-token 上下文检索；日志确认图重放。
- 短请求累计 draft 43 token、接受 38 token，接受率 **88.4%**，
  未达到 99% 目标。该样本不能替代同工作负载基线对照。
- AIME2024、端到端 scale sweep、SWA Q 消融尚未执行，M2 精度验收未完成。
- 修改的 Python 文件通过 Ruff 检查；`bash format.sh ci` 因环境缺少
  `pre-commit` 未能执行完整检查。

远程原始记录：`/mnt/share/t00970481/c4a8-validation-20260930/`。
本次创建的服务已停止，共享卡上原有进程保留。

## 压缩 KV 计算格式修正

用户明确最终计算路径后，补齐 c4/c128 的 nope 和 rope 两部分在 attention
读入时的 HiF8(1) 舍入：`FP4 × block scale → HiF8 → QK/PV`。
写入的 BF16 cache 保留 FP4 反量化值，读取转换不修改 cache。
此处 scale=1 沿用既有压缩 KV kernel 约定；Q 仍为 HiF8(8)。
上面的初版模型输出和 MTP 接受率不代表此次修正后的结果。


修正后验证：62 项单元回归通过；默认 32 + BF16 scale 的 NPU 76 项检查通过，
其中包含原 packed 18 项逐 bit 回归及 3 项 ACL 图重放。
另用 `--kv-block-size 16 --kv-scale-dtype float8_e4m3fn --skip-graph`
完成 55 项 NPU 检查（54 对拍 + scatter）；两组均扫 P scale=8/1/0.5 及 P 开关。
合计 131 项 NPU 检查，最大平均绝对误差 3.7282006815075874e-08，最大元素误差 0.000244140625。
Ruff 和 git diff --check 通过。此次未重跑真实权重服务和 AIME；旧版接受率不适用于新路径。
首轮长进程以 137 退出，原因未确认；以上结果来自随后三批完整重跑。
诊断支持 --p-scales 分批及逐用例落盘。新证据文件为 `diag-compute-hif8*.json`；启动脚本默认量化分组保持 32 + BF16 scale。


## 16 元素分组与 E4M3 scale 启动脚本

`tests/e2e/pull_request/one_card/serve_dsa_bf16_sim_b16_e4m3.sh` 在原脚本基础上设置：

```json
{"kv_pseudo_quant_block_size": 16, "kv_pseudo_quant_scale_dtype": "float8_e4m3fn"}
```

同时作用于 c4/c128 压缩 KV，FP4 仍采用默认 C7。原脚本保留 32 + BF16 scale。
两者都使用 BF16 cache 和读入时的 HiF8(1) 计算格式仿真，分页大小仍为 128。
新脚本保留原来的卡号、端口和模型名；它用于替换原脚本启动同一服务。

2026-09-30 按用户要求，将远程连接改为 `root@141.61.133.123:22`，
密钥 `~/.ssh/id_ed25519`，工作目录 `/mnt/share/t00970481/vllm-ascend`。
该目录的既有 14 个文件已与最新同步版本逐一核对一致。
本次只完成脚本 Bash 语法和启动参数检查，没有启动模型服务。
在配置好 vLLM 的运行环境中，从仓库目录执行：

```bash
bash tests/e2e/pull_request/one_card/serve_dsa_bf16_sim_b16_e4m3.sh
```
