#!/usr/bin/env bash
# C4A8-DSA: compressed KV FP4 with block=16 and FP8 E4M3 scales.
# MXFP8 cache, BF16 dequant and HiF8 compute simulation; select verified idle cards.

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-2,3,4,5}"
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=false
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ASCEND_KV_CACHE_BF16_SIM=0
export VLLM_ASCEND_DSA_TRITON_P_HIF8=1
export VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE=0
export VLLM_ASCEND_DSA_TRITON_HIF8_SCALE="${VLLM_ASCEND_DSA_TRITON_HIF8_SCALE:-1.0}"
export VLLM_ASCEND_DSA_TRITON_SWA_KV_HIF8_SCALE="${VLLM_ASCEND_DSA_TRITON_SWA_KV_HIF8_SCALE:-8.0}"
export VLLM_ASCEND_DSA_TRITON_CMP_KV_HIF8_SCALE="${VLLM_ASCEND_DSA_TRITON_CMP_KV_HIF8_SCALE:-1.0}"
vllm serve /mnt/share/weight/DeepSeek-V4-Flash \
  --served-model-name dsv \
  --host 127.0.0.1 \
  --port 9002 \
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
  --additional-config '{"kv_pseudo_quant_fp4_format":"c7","kv_pseudo_quant_block_size":16,"kv_pseudo_quant_scale_dtype":"float8_e4m3fn","enable_cpu_binding":"True","multistream_overlap_shared_expert":true,"enable_qkv_pseudo_quant":true,"enable_q_pseudo_quant":true,"enable_q_pseudo_quant_swa":true,"enable_dsa_triton_decode":true,"enable_dsa_triton_prefill":true,"enable_qkv_pseudo_quant_c128":true,"enable_q_pseudo_quant_c128":true,"enable_dsa_triton_decode_c128":true,"enable_dsa_triton_prefill_c128":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
