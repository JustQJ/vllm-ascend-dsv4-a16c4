# FP4 → HiF8 与经过 MXFP8 cache 的等价性检查

诊断脚本：`tests/e2e/pull_request/one_card/diag_fp4_mxfp8_hif8.py`。

- `F(x)`：当前 FP4 E2M1/C7，block=16，scale 为 E4M3，反量化结果为 BF16。
- `M(x)`：真实 `kv_compress_epilog` 写入后读回，使用旧路径的 group=64、
  quant_mode=2、round_scale_flag=True、layout=1。CPU 解码到 FP32，与 Triton 读路径一致。
- `H1(x)`：当前 Python HiF8 伪量化函数，固定 scale=1，在 CPU 上执行。

本脚本不通过 BF16 scatter 适配器，不启动模型服务。先验证正负二次幂值的
packed 布局和非连续 slot 映射，再分别统计 nope/rope 在 M 前后及 H1 后的误差。
报告中记录实际加载的量化源码路径、SHA256、脚本指纹与版本。

## 执行

在安装好 vLLM Ascend 自定义算子的环境中，从仓库根目录执行：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export ASCEND_CUSTOM_OPP_PATH="$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH"
export ASCEND_RT_VISIBLE_DEVICES=1  # 先确认空闲
python tests/e2e/pull_request/one_card/diag_fp4_mxfp8_hif8.py \
  --output /tmp/fp4_mxfp8_hif8.json \
  --save-counterexamples /tmp/fp4_mxfp8_hif8_examples
```

必须在 Python 启动前配置 vendor 库路径；仅在进程内 bootstrap 不能保证
`aclnnKvCompressEpilog` 被找到。以上 vendor 路径应与实际安装位置一致。

默认运行 11 组输入，包括不同标准差随机值、异幅值分组、E4M3 scale 枚举、
舍入边界与零。`--input kv.pt` 可换成保存为单个 tensor 的真实量化前 KV，
要求形状为 `[...,512]`；更大数据建议切成小批保存后运行。

退出码 0 表示诊断完成，不代表两条路径等价。加 `--require-equal` 后，
检测到不一致会以 2 退出。报告中的 `equal_on_tested_inputs` 才是比较结论。

## 2026-10-08 实测

123 / tp_a8c4_csa / 1 号卡，torch 2.10.0、torch_npu 2.10.0.post4。
使用远程当前量化实现（其 SHA256 在报告中），没有覆盖该实现。

- 布局对照通过，11 组共比较 3,804,160 个元素。
- H1 后仍有 79,042 个元素不同，占 2.0778%；所有差异在 nope，rope 全部一致。
- 标准差为 1 的高斯样本：524,288 个元素中 18,230 个不同，占 3.4771%；
  最大绝对差 0.25。仅计算 nope 时差异比例为 3.9738%。
- 极端 scale 枚举也包含更大绝对误差；这些合成数据比例不能代表真实模型 KV 分布或精度损失。

一个实际算子反例：

| 阶段 | 数值 |
| --- | ---: |
| FP4 反量化 F(x) | 1.3125 |
| 直接 H1(F(x)) | 1.375 |
| 经 MXFP8 cache 的 M(F(x)) | 1.25 |
| H1(M(F(x))) | 1.25 |

该元素 FP4 scale 为 0.4375，MXFP8 scale 为 0.0078125。
因此旧 cache 的额外量化误差不会被最终 HiF8 转换完全消除，不能认为两条路径严格等价。
报告与完整反例行张量位于 `/mnt/share/t00970481/c4a8-cache-equivalence-20261008/`。
