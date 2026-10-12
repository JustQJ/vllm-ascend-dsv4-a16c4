#!/usr/bin/env bash
set -euo pipefail

# triton：优化版 Triton；native：原生 Ascend C 算子。
ATTN_IMPL="${ATTN_IMPL:-triton}"
PORT="${PORT:-9003}"

case "${ATTN_IMPL}" in
  triton) USE_TRITON=true ;;
  native) USE_TRITON=false ;;
  *)
    echo "ATTN_IMPL 必须为 triton 或 native" >&2
    exit 1
    ;;
esac

# 启动前确认所选卡空闲。
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-2,3,4,5}"
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=false
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# 保留原生 MXFP8 cache，关闭 P HiF8 伪量化。
export VLLM_ASCEND_KV_CACHE_BF16_SIM=0
export VLLM_ASCEND_DSA_TRITON_P_HIF8=0

# 关闭旧 Triton 路径；优化版由 additional-config 控制。
export VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE=0

ADDITIONAL_CONFIG=$(cat <<EOF
{
  "enable_cpu_binding": "True",
  "multistream_overlap_shared_expert": true,

  "enable_qkv_pseudo_quant": false,
  "enable_qkv_pseudo_quant_c128": false,
  "enable_q_pseudo_quant": false,
  "enable_q_pseudo_quant_c128": false,
  "enable_q_pseudo_quant_swa": false,

  "enable_dsa_triton_decode": ${USE_TRITON},
  "enable_dsa_triton_prefill": ${USE_TRITON},
  "enable_dsa_triton_decode_c128": ${USE_TRITON},
  "enable_dsa_triton_prefill_c128": ${USE_TRITON}
}
EOF
)

echo "Attention backend: ${ATTN_IMPL}"
echo "NPU devices: ${ASCEND_RT_VISIBLE_DEVICES}"
echo "Port: ${PORT}"

exec vllm serve /mnt/share/weight/DeepSeek-V4-Flash \
  --served-model-name dsv \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --max-model-len 135000 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --safetensors-load-strategy prefetch \
  --enable-expert-parallel \
  --data-parallel-size 4 \
  --api_server_count 1 \
  --async-scheduling \
  --block-size 128 \
  --no-enable-prefix-caching \
  --tokenizer-mode deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v4 \
  --speculative-config '{"num_speculative_tokens":1,"method":"deepseek_mtp","enforce_eager":true}' \
  --additional-config "${ADDITIONAL_CONFIG}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'