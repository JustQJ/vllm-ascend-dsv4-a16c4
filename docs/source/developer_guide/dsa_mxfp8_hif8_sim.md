# DSA MXFP8 cache with HiF8 compute simulation

When `VLLM_ASCEND_KV_CACHE_BF16_SIM` is unset or `0`, the existing switches
independently control Q quantization, KV quantization and Triton routing.
There is no combined simulation-mode switch or all-flags requirement. Setting the BF16 switch to `1` preserves the BF16 cache
implementation saved at `0b46a21488fd686c2f7f611f8a752392c4d04376`.

## Configuration

For the full simulation, enable the following existing `additional-config` switches:

```json
{
  "enable_qkv_pseudo_quant": true,
  "enable_qkv_pseudo_quant_c128": true,
  "enable_q_pseudo_quant": true,
  "enable_q_pseudo_quant_c128": true,
  "enable_q_pseudo_quant_swa": true,
  "enable_dsa_triton_decode": true,
  "enable_dsa_triton_prefill": true,
  "enable_dsa_triton_decode_c128": true,
  "enable_dsa_triton_prefill_c128": true,
  "kv_pseudo_quant_block_size": 16,
  "kv_pseudo_quant_scale_dtype": "float8_e4m3fn",
  "kv_pseudo_quant_fp4_format": "c7"
}
```

Each switch can be changed independently for ablation:

| Switch | Controlled location |
| --- | --- |
| `enable_qkv_pseudo_quant` | C4 compressed KV FP4 before writing; C4 and pure-SWA layers' KV HiF8 after decoding |
| `enable_qkv_pseudo_quant_c128` | C128 compressed KV FP4 before writing; that layer's SWA and compressed KV HiF8 after decoding |
| `enable_q_pseudo_quant` | C4 layer Q HiF8 |
| `enable_q_pseudo_quant_c128` | C128 layer Q HiF8 |
| `enable_q_pseudo_quant_swa` | Pure-SWA layer Q HiF8 |
| `enable_dsa_triton_decode` / `enable_dsa_triton_prefill` | C4 and pure-SWA routing for that phase |
| `enable_dsa_triton_decode_c128` / `enable_dsa_triton_prefill_c128` | C128 routing for that phase |

For example, setting only `enable_q_pseudo_quant_swa=false` leaves the pure-SWA
Q in BF16. It does not change KV quantization, P quantization, cache layout or
attention routing. The KV flags govern both K and V because they share storage.
SWA KV never receives FP4 quantization. P in both SWA and CSA is controlled only
by `VLLM_ASCEND_DSA_TRITON_P_HIF8` (default `1`), independently of these flags.

Turning a Triton route off selects the existing Ascend-C attention path for
that phase, which does not implement the Triton read-time HiF8/P simulation.
Keep the legacy `VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE=0` to let the above routing
flags select the attention implementation. BF16 cache retains its existing
all-Triton routing requirement and write/read quantization behavior.

The FP4 format parameters affect only enabled FP4 quantization. CPU binding
and shared-expert overlap do not control quantization.

Use the repository-root `serve_dsa_mxfp8_sim_b16_e4m3.sh` launcher. It sets
BF16 cache off, P quantization on, and defaults P scale to 1; it uses port 9002.
Select available cards before launching. The existing BF16 launcher is unchanged.

## KV HiF8 scales

Set these independently before starting the worker:

```bash
export VLLM_ASCEND_DSA_TRITON_SWA_KV_HIF8_SCALE=8.0
export VLLM_ASCEND_DSA_TRITON_CMP_KV_HIF8_SCALE=1.0
export VLLM_ASCEND_DSA_TRITON_HIF8_SCALE=1.0  # P only
```

The new KV variables accept positive finite floats; defaults are 8 and 1.
They change HiF8 rounding for both K and V, across NoPE and RoPE, independently
of Q and P. They do not change whether quantization is enabled. The launcher
preserves supplied values. C4 and C128 share the compressed KV scale.

SWA scale applies to packed-cache read-time conversion. BF16-cache SWA was
already quantized at write time and retains its existing scale 8 there.
Compressed scale applies to Triton reads of both packed and BF16 caches.
Defaults preserve the previous numerical path. Scales are Triton compile-time
constants; restart workers to change them, including any captured ACL graphs.

## Numerical path (default scales)

| Object | Conversion |
| --- | --- |
| Compressed KV, ratio 4/128 | BF16 → FP4 E2M1/C7 block16, E4M3 scale round-trip → existing MXFP8 writer → BF16 → HiF8(1) |
| SWA KV, all layer types | BF16 → existing MXFP8 writer → BF16 → HiF8(8) |
| Query, all layer types | Existing HiF8(8) round-trip |
| SWA and compressed P | Joint-rowmax exp scores → HiF8(P scale), used in numerator and denominator |

HiF8(s) means quantize/dequantize `x/s` and multiply by `s`. KV compute
conversion is independent of `VLLM_ASCEND_DSA_TRITON_P_HIF8`. P scale still
uses `VLLM_ASCEND_DSA_TRITON_HIF8_SCALE`. The learned sink is unquantized and
contributes only to the joint rowmax and denominator.

The writer remains `kv_compress_epilog(group64, mode2, round_scale=True,
layout1)`. It quantizes only NoPE. Each token retains the 640-byte layout:
128 bytes RoPE BF16, 448 bytes NoPE E4M3, seven E8M0 scales, 57 padding bytes.
Both segments undergo read-time HiF8 conversion for K and V. The intermediate
BF16 cast occurs inside the attention kernel, without materializing another
cache. FP4 grouping of 16 is distinct from the paged-cache block size of 128.

This is floating-point simulation, not native HiF8 matrix multiplication.
The extra MXFP8 stage is intentionally allowed to differ from BF16-cache
simulation. Packed-cache HiF8 includes the current Python zero, tiny-value and
saturation behavior; BF16 cache retains its prior arithmetic. Packed-cache
partial configurations now use the same independent KV and P semantics as
the full configuration.

## Validation

Run the targeted unit tests, then on an available A5 device:

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export ASCEND_CUSTOM_OPP_PATH="$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:$LD_LIBRARY_PATH"
export ASCEND_RT_VISIBLE_DEVICES=1  # verify availability before selecting
python tests/e2e/pull_request/one_card/diag_dsa_mxfp8_hif8.py --output /tmp/mxfp8-hif8.json
```

The diagnostic writes real caches with reversed slots and a padded `-1` slot,
decodes their bytes on CPU, and compares ratio 1/4/128 across decode, MTP,
prefill and empty-compressed-context cases. It sweeps Q/KV/P independently on/off and P scales 1/8,
checks HiF8 boundaries exactly, and replays ACL graphs after length/cache
updates. The writer receives a flat `cache.view(-1, 1, 640)` as in the device
adapter; passing the four-dimensional page shape directly gives an incorrect
row stride to the current binding.

Use `diag_triton_vs_ref.py` for BF16 oracle tests. The original packed
baseline has different SWA P and KV-switch semantics and is not an equality
oracle for the independent-switch implementation. End-to-end quality and throughput measurements
must be reported separately from these operator checks.

### Initial implementation validation on 2026-10-08

These results describe commit `bfa40a79`, before the switch-decoupling correction.

On 141.61.133.123, container `tp_a8c4_csa`, physical card 1:

- 90 targeted unit tests passed.
- 54 new-mode NPU checks passed: two exact HiF8 boundary probes, one real-writer
  check, 48 attention comparisons and three ACL graph replay checks. All 48
  attention outputs were bit-equal to the CPU oracle for these synthetic inputs.
- Existing regression diagnostics passed 76 default BF16/packed checks and
  55 BF16 block16/E4M3 checks, including 18 old-packed bitwise comparisons.
- Another 36 BF16 comparisons against the saved implementation were bit-equal,
  including BF16 precedence over the internal packed-mode argument.
- Across the 108 BF16 oracle comparisons, maximum mean error was
  `3.7282006815075874e-08`, maximum element error `0.000244140625`.
- Changed Python files passed Ruff; shell syntax and diff checks passed.
  Full `format.sh ci` was unavailable because pre-commit was not installed.

Reports: `/mnt/share/t00970481/c4a8-mxfp8-validation-20261008/`.
These are operator and synthetic-input results. No new model service was
started, and end-to-end model quality and throughput were not remeasured.

### Independent-switch correction validation on 2026-10-08

On the same host/container, physical card 1:

- 111 targeted unit tests passed, including actual pure-SWA model prefill/decode
  dispatch with Q, KV and routing independently enabled or disabled.
- 201 NPU checks passed: 192 Q/KV-HiF8/P combinations across three ratios,
  four attention cases and P scales 1/8; two HiF8 boundary probes; one real-writer
  check; six ACL graph replays with KV HiF8 on/off and changing lengths/cache.
- 160 of the 192 oracle outputs were bit-equal. Maximum mean absolute error
  was `4.76837158203125e-07`; maximum element error was `0.0009765625`.
- 72 comparisons with `bfa40a79` were bit-equal: 36 full-enabled packed cases
  and 36 BF16 cases covering block16/E4M3 and block32/BF16 scales.
- Changed Python files passed Ruff, and diff checks passed. Full CI still
  requires the unavailable pre-commit dependency. No model service was started;
  end-to-end model quality and throughput were not remeasured.

Reports: `/mnt/share/t00970481/c4a8-independent-flags-20261008/`.


### Configurable KV scale validation on 2026-10-08

135 targeted unit tests and 64 NPU checks passed on the same A5 host/container:
24 packed/BF16 default-scale comparisons were bit-equal to `8129f44d`; 36
custom-scale cases covered SWA/CMP scales `(1,1)`, `(8,8)` and `(0.5,2)` across
ratio 1/4/128, decode/MTP/prefill and P on/off. Three ACL graph replays and a
real-writer check passed. Unit tests cover defaults, invalid scale rejection
and separate forwarding of SWA/CMP/P scales. Ruff, shell syntax and diff
checks passed. Full model quality and throughput were not remeasured.

Run the focused diagnostic with `diag_dsa_kv_hif8_scales.py --baseline
<8129f44d-triton.py> --output <report.json>`. Reports are stored under
`/mnt/share/t00970481/c4a8-kv-scales-20261008/`.
