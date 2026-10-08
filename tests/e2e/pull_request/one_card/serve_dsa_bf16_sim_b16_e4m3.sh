#!/usr/bin/env bash
# C4A8-DSA: compressed KV FP4 with block=16 and FP8 E4M3 scales.
# BF16 cache and HiF8 compute simulation; select verified idle cards.
set -eo pipefail
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}"
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=false
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ASCEND_KV_CACHE_BF16_SIM=1
export VLLM_ASCEND_ENABLE_DSA_TRITON_DECODE=0
export VLLM_ASCEND_DSA_TRITON_HIF8_SCALE="${VLLM_ASCEND_DSA_TRITON_HIF8_SCALE:-8.0}"
exec vllm serve /mnt/share/weight/DeepSeek-V4-Flash \
  --served-model-name dsv-c4a8-sim --host 127.0.0.1 --port 19001 \
  --max-model-len 8192 --max-num-batched-tokens 512 --max-num-seqs 4 \
  --gpu-memory-utilization 0.80 --safetensors-load-strategy prefetch \
  --enable-expert-parallel --data-parallel-size 4 --async-scheduling \
  --block-size 128 --no-enable-prefix-caching --tokenizer-mode deepseek_v4 \
  --reasoning-parser deepseek_v4 \
  --speculative-config '{"num_speculative_tokens":1,"method":"deepseek_mtp","enforce_eager":true}' \
  --additional-config '{"kv_pseudo_quant_block_size":16,"kv_pseudo_quant_scale_dtype":"float8_e4m3fn","enable_cpu_binding":false,"multistream_overlap_shared_expert":true,"enable_qkv_pseudo_quant":true,"enable_q_pseudo_quant":true,"enable_q_pseudo_quant_swa":true,"enable_dsa_triton_decode":true,"enable_dsa_triton_prefill":true,"enable_qkv_pseudo_quant_c128":true,"enable_q_pseudo_quant_c128":true,"enable_dsa_triton_decode_c128":true,"enable_dsa_triton_prefill_c128":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[2,4,8]}'
