# HiF8 全伪量化仿真方案（C4A8-DSA，bf16 cache 版）

> 目标：验证精度方案——SWA KV 用 HiF8、cmp KV 用 FP4、q 与 P 用 HiF8——端到端精度影响。
> 实现方式：**全部伪量化（quant→dequant round-trip），KV cache 直接存 bf16**，
> 不实现任何新的存储量化算子。
>
> 基线分支：`dsv4-a16c4`（起点 commit `daf109e72020e60f2b9ddac6f9b6827cd7981b84`）。文中行号以该链路当前代码为准。

---

## 1. 背景：当前量化链路（改造前）

```
SWA KV:  bf16 ──────────────────────────────► MXFP8 真存储（kv_compress_epilog）
cmp KV:  bf16 ►FP4 伪量化 round-trip► bf16 ──► MXFP8 真存储（kv_compress_epilog）
q:       bf16 ►HiF8(8) 伪量化 round-trip► bf16（c4/c128 层）
读出:    fp8_e4m3 + e8m0 反量化 ► [cmp] value 再过 HiF8(1) 仿真
P:       [cmp 支 only] HiF8(8) 仿真（SWA 支全精度）
```

物理 cache：`[num_blocks, 128, 1, 640]`，dtype `float8_e4m3fn`，
每 token 640B = `[rope 128B bf16 | nope 448B fp8_e4m3 | 7×e8m0 scale | pad 57B]`。

问题：KV 的 HiF8 只能以伪量化形式存在，`kv_compress_epilog` 输出 MXFP8，
SWA 的 HiF8 仿真会被后续 MXFP8 存储误差污染；P 的 HiF8 未覆盖 SWA 支。

---

## 2. 目标数据流（改造后：全伪量化 + bf16 cache）

```
SWA KV:  bf16 ►HiF8(8) 伪量化 round-trip► bf16 ──► bf16 cache 直存
cmp KV:  bf16 ►FP4 伪量化 round-trip►    bf16 ──► bf16 cache 直存（现状已有）
q:       bf16 ►HiF8(8) 伪量化 round-trip► bf16（c4/c128 层不变；
         纯 SWA 层新增可选开关 enable_q_pseudo_quant_swa，默认关）
读出:    bf16 直接 load，无任何解码
P:       SWA 支 + cmp 支都过 HiF8(8) 伪量化（in-kernel round-trip）
```

### 量化矩阵（改造后）

| 层 / 分支 | q | KV 写入 | KV 存储 | P |
|---|---|---|---|---|
| 纯 SWA 层 | HiF8(8)（新开关，默认关 = 保持 bf16） | HiF8(8) 伪量化 | bf16 | HiF8(8)（新） |
| c4/c128 SWA band | HiF8(8) 仿真（不变） | HiF8(8) 伪量化 | bf16 | HiF8(8)（新） |
| c4/c128 compressor 支 | HiF8(8) 仿真（不变） | FP4 伪量化（不变） | bf16 | HiF8(8)（不变） |

### 仿真误差谱（重要，报告时须说明）

- 旧链：cmp KV = FP4 + MXFP8 + HiF8(1) 三层叠加；SWA KV = MXFP8 一层。
- 新链：cmp KV = FP4 一层；SWA KV = HiF8 一层；P（两支）= HiF8 一层。
- **MXFP8 存储误差从仿真中消失**——本方案测的是"纯 C4A8（HiF8+FP4）"精度。

---

## 3. 设计要点

1. **叠加式改造（硬约束）**：所有新行为挂在新开关后且**默认关闭**。开关全关时，
   代码路径与现状完全一致——现有 c4a16 特性一律不受影响，包括：
   `enable_q_pseudo_quant(_c128)` / `enable_qkv_pseudo_quant(_c128)` 的语义与
   默认值、Triton 路由开关、MXFP8 真存储（`kv_compress_epilog`）、ascend-c
   attention 路径、kernel 的 packed 解码路径。实现方式：kernel 用 `tl.constexpr`
   双模分支（**不删原路径**），cache spec / scatter / 量化插入点全部 if 分支。
2. **零新算子**：写路径复用现有伪量化函数 + 现有 scatter；读路径以分支旁路为主。
3. **cache 布局回归简单形态（仅 bf16 模式）**：`[num_blocks, 128, 1, 512]` bf16
   （nope 448 + rope 64 连续存储），640B 打包、e8m0 scale、pad 全部消失。
4. **scale 约定**：SWA KV 与 q 一致，静态 per-tensor 8.0（2 的幂、无缩入舍入误差、
   graph 友好）；P 沿用 `VLLM_ASCEND_DSA_TRITON_HIF8_SCALE`（默认 8.0）。
5. **强制 Triton attention（仅 bf16 模式）**：ascend-c 稀疏注意力算子要求 640B
   packed 输入（传 bf16 直接 `GRAPH_FAILED`），因此 bf16 cache 模式下**所有层
   （含纯 SWA 层）**必须走 Triton kernel。
6. **开关正交性**：`enable_q_pseudo_quant_swa`（纯 SWA 层 q）与 bf16 总开关
   `VLLM_ASCEND_KV_CACHE_BF16_SIM` **正交**——q 伪量化发生在 attention 之前、
   round-trip 后仍是 bf16，因此该开关在现有 MXFP8 模式（含 ascend-c 路径）下
   同样可用；其余新行为（SWA KV 伪量化、P 扩 SWA、bf16 存储）统一受总开关控制。

---

## 4. 修改清单

### 4.1 `vllm_ascend/attention/dsa_v1.py`

1. **SWA KV 写入前加 HiF8 伪量化**（唯一的新量化点，prefill/decode 两处，
   位于 `dsa_kv_compress_scatter(swa_kv_cache, kv, ...)` 之前）：

   ```python
   if envs.VLLM_ASCEND_KV_CACHE_BF16_SIM:
       kv = pseudo_quantize_hif8_per_tensor_fixed_scale(kv, scale=8.0)
   DeviceOperator.dsa_kv_compress_scatter(swa_kv_cache, kv, slot_mapping)
   ```

2. **纯 SWA 层 q HiF8 伪量化（新开关，默认关）**：`__init__` 读取
   `enable_q_pseudo_quant_swa`（AscendConfig，默认 False），q 量化门控扩展
   （prefill :2116 与 decode :2496 两处同步）：

   ```python
   if (
       self.compress_ratio == 4 and self.enable_q_pseudo_quant
   ) or (
       self.compress_ratio == 128 and self.enable_q_pseudo_quant_c128
   ) or (
       self.compress_ratio <= 1 and self.enable_q_pseudo_quant_swa   # 新增
   ):
       q = pseudo_quantize_hif8_per_tensor_fixed_scale(q, scale=8.0)
   ```

   开关关闭时纯 SWA 层 q 保持 bf16（现状）；开启后与其他层一致。
   该开关与 bf16 总开关正交（设计要点 6）。

3. cmp KV 的 FP4 伪量化调用点（:2259/:2624）**不动**。
4. **纯 SWA 层 Triton 路由（仅 bf16 模式）**：`compress_ratio <= 1` 分支
   （:2122/:2669）当前无条件走 `attn_op`，需增加 Triton 分支（调用
   `_dsa_triton_decode/_prefill` 的 `cmp_ratio=1` 模式；kernel 本身已支持，
   但生产 dispatch 从未接入）。bf16 总开关关闭时保持原 `attn_op` 路径不变。
5. `__init__` 加配置互斥校验：`VLLM_ASCEND_KV_CACHE_BF16_SIM=1` ⇔
   decode+prefill 全走 Trititon（含 c128 开关），否则 raise。
   `enable_q_pseudo_quant_swa` 不参与该校验（正交开关）。

### 4.2 `vllm_ascend/device/device_op.py`

`A5DeviceAdaptor.dsa_kv_compress_scatter`（:1294）加模式分支：

```python
@staticmethod
def dsa_kv_compress_scatter(cache, x, slot_mapping):
    if envs.VLLM_ASCEND_KV_CACHE_BF16_SIM:
        # bf16 直存：伪量化已在调用方完成，这里只散写
        torch.ops._C_ascend.npu_scatter_nd_update_v2(
            cache.view(-1, 1, cache.shape[-1]), slot_mapping,
            x.view(-1, x.shape[-1]))
        return
    torch.ops._C_ascend.kv_compress_epilog(...)   # 原 MXFP8 路径保留
```

⚠️ 验证点：A5 的 compressor slot mapping 是 **flat 格式**
（`get_dsa_compressor_slot_mapping_format` 返回 `DSA_COMPRESSOR_SLOT_MAPPING_FLAT`），
与非 A5 的 BLOCK_OFFSET 格式不同；flat id 直接索引 `.view(-1, 1, 512)` 的第一维，
理论兼容，需实测确认 SWA 与 cmp 两个 slot_mapping 源都成立。

### 4.3 `vllm_ascend/models/deepseek_v4.py`

`AscendDeepseekV4SWACache.get_kv_cache_spec`（:185-206）：

```python
bf16_sim = envs.VLLM_ASCEND_KV_CACHE_BF16_SIM
if get_ascend_device_type() in {AscendDeviceType.A5} and not bf16_sim:
    self.dtype = torch.float8_e4m3fn
    vllm_config.cache_config.cache_dtype = "float8_e4m3fn"
cached_head_size = (self.head_dim + 128) if (A5 and not bf16_sim) else self.head_dim
```

即 bf16 模式下走与非 A5 相同的形状（512 维）。同步确认 cmp KV pool 的 spec
（upstream sparse_swa 同族类）同样落到 512/bf16。

### 4.4 `vllm_ascend/attention/kv_quant_sparse_attn_triton.py`（双模分支，不删原路径）

1. **布局双模**：新增 `BF16_CACHE: tl.constexpr`。`False` 时保留现有 packed
   路径（三视图 reinterpret 加载、`_e8m0_decode`、scale 乘法）**原样不变**；
   `True` 时整行 512 维 bf16 直接 load（`nope = load(...448)`，
   `rope = load(...64)`，均 `.to(tl.float32)`），无 scale 乘法。
   `SCALE_DIM/SCALE_OFFSET/PACKED_BYTES` 常量与 `Scale_ptr` 传参保留（bf16 分支不用）。
2. **value 的 `_hif8_quant(nope_dequant/rope, 1.0)`（:148/:194）**：仅 bf16 模式下
   旁路——SWA 已在写入时做 HiF8 仿真、cmp 做 FP4 仿真，读出不再二次舍入；
   packed 模式保持现状。
3. **P 量化扩到 SWA 支（仅 bf16 模式）**：`BF16_CACHE=True` 时 ori tile 也执行
   `p = _hif8_quant(tl.exp(score - m_final), HIF8_SCALE)`；packed 模式下 `:345`
   注释行**保持注释现状**。two-pass global rowmax 结构不变（SWA 分数本就参与
   联合 rowmax，分母正确性不受影响）。
4. prefill kernel（`kv_quant_sparse_attn_triton_prefill`）同步 1-3。
5. wrapper（`kv_quant_sparse_attn_triton_decode/prefill`）按 `BF16_CACHE`
   传 constexpr 并按新布局传参。

### 4.5 开关（全部默认关闭，叠加在 c4a16 现有开关之上）

- `vllm_ascend/ascend_config.py` + `additional_config`：
  - `enable_q_pseudo_quant_swa`（默认 False）：纯 SWA 层 q HiF8 伪量化，
    与 bf16 总开关正交，命名对齐现有 `enable_q_pseudo_quant(_c128)` 风格。
- `vllm_ascend/envs.py`：
  - `VLLM_ASCEND_KV_CACHE_BF16_SIM`（默认 0）：总开关，控制 cache spec、scatter
    分支、SWA KV 伪量化、kernel `BF16_CACHE` constexpr、P 扩 SWA。
  - 复用现有 `VLLM_ASCEND_DSA_TRITON_HIF8_SCALE`（P 的 scale，默认 8.0）。
- `vllm_start_dp.sh`：追加示例（开关全关时脚本行为与现状一致）：
  - `VLLM_ASCEND_KV_CACHE_BF16_SIM=1`
  - `"enable_q_pseudo_quant_swa": true`（如需纯 SWA 层 q 量化）
  - （如需 SWA P scale 调优）`VLLM_ASCEND_DSA_TRITON_HIF8_SCALE`

### 4.6 参考实现与诊断

- `kv_quant_sparse_attn_sharedkv_reference.py`：加 bf16-cache 模式（直接收 bf16
  `[*, 1, 512]`，`dequant_packed_kv` 旁路）；SWA 的 P 量化对齐 Triton。
- `diag_triton_vs_ref.py`：加 bf16 模式对拍（`cmp_ratio=1/4/128` 三形态，
  覆盖 decode 与 MTP `tokens_per_seq=2`）。

---

## 5. 实施顺序与验证

| 里程碑 | 内容 | 验证 |
|---|---|---|
| M1 打通 | spec 分支 + scatter 分支 + SWA 伪量化 + 纯 SWA q 开关 + Triton kernel 双模化 + 纯 SWA 层路由 + 开关/校验 | **回归第一步：新开关全关，跑 c4a16 现有配置确认行为与现状一致（含 diag 对拍逐 bit）**；随后开新开关 diag 对拍（mean err 目标 1e-3 量级——无存储量化后应显著优于 2.2e-3 旧基线）；smoke 5 类问题 |
| M2 精度 | 端到端 | aime2024 对比；`HIF8_SCALE` sweep（8→1→0.5，SWA/cmp 可分）；纯 SWA q 开关 on/off 消融；MTP acceptance rate ≥99% 回归 |
| M3（可选） | SWA P scale 独立开关 | 短上下文质量专项 |

---

## 6. 风险清单

1. **KV 内存 +60%**（640B→1024B/token）：长上下文容量显著缩水，
   135k × 64 seqs 可能放不下；实验时调 `max_model_len` / `max_num_seqs` /
   `gpu-memory-utilization`。本方案**只输出精度结论，无可部署形态**——内存收益
   属于后续真量化阶段（届时再立项，不在本方案内）。
2. **纯 SWA 层 Triton 路由是新代码**：kernel `cmp_ratio=1` 模式只被 diag 用过，
   生产接入需过 decode / MTP / prefill 三形态——本方案唯一有实作风险的部分。
3. **SWA P 的 HiF8(8.0) 是已知次优点**：`p ∈ (0,1]`，`p/8 ∈ (0,0.125]` 落 HiF8
   低精度带（~12% 相对误差）。SWA 是近程精确注意力，M2 必跑 scale sweep，
   必要时给 SWA 单独 scale。
4. **A5 flat slot_mapping 与 scatter_nd_update_v2 配合**：理论兼容（4.2），
   需实测 SWA 与 cmp 两个 slot_mapping 源。
5. **配置互斥与叠加约束**：bf16 模式与 ascend-c attention / `kv_compress_epilog`
   互斥，靠 `__init__` 校验兜底；所有新开关默认关闭，全关时与 c4a16 现状行为
   完全一致（M1 首项回归验证）；`enable_q_pseudo_quant_swa` 为正交开关，
   可单独在 MXFP8 模式下使用。

---

## 7. 附录：涉及文件索引（基线）

| 文件 | 角色 | 本方案改动 |
|---|---|---|
| `vllm_ascend/attention/pseudo_quant.py` | HiF8/FP4 伪量化实现 | 无（直接复用） |
| `vllm_ascend/attention/dsa_v1.py` | 伪量化插入点 / dispatch | SWA 伪量化 + 纯 SWA q 开关 + 纯 SWA 层 Triton 路由 + 校验 |
| `vllm_ascend/device/device_op.py` | `kv_compress_epilog` 调用（:1294） | scatter 分支 |
| `vllm_ascend/models/deepseek_v4.py` | cache spec（:177） | bf16/512 分支 |
| `vllm_ascend/attention/kv_quant_sparse_attn_triton.py` | Triton attention | 删 packed 解码 + P 扩 SWA |
| `vllm_ascend/attention/kv_quant_sparse_attn_sharedkv_reference.py` | 参考实现 | bf16 模式 |
| `vllm_ascend/envs.py` | 开关 | `VLLM_ASCEND_KV_CACHE_BF16_SIM` |
| `vllm_ascend/ascend_config.py` | additional_config 开关 | `enable_q_pseudo_quant_swa` |
| `vllm_start_dp.sh` | 拉起脚本 | 追加开关 |
