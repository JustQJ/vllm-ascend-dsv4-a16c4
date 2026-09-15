export ASCEND_SLOG_PRINT_TO_STDOUT=0 # 1/0 是否打屏
export ASCEND_GLOBAL_LOG_LEVEL=2
export ASCEND_HOST_LOG_FILE_NUM=1000
# export ASCEND_LAUNCH_BLOCKING=1 # 强制同步日志

export ASCEND_PROCESS_LOG_PATH=/mnt/share/t00970481/tmp/plog

# source /usr/local/Ascend/driver/bin/setenv.bash
# source /usr/local/Ascend/cann-9.1.T560/set_env.sh
# source /usr/local/Ascend/cann/set_env.sh

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7

# Keep attention (DSA) out of the ACL graph: capture the FULL decode graph in
# segments split at every attention forward; each attention runs eagerly
# between captured segments. Decode + prefill are both covered (prefill
# already runs eager, so this mainly affects the FULL decode graph).
# export VLLM_ASCEND_ATTN_EAGER_BREAK=1
# export VLLM_ASCEND_DSA_TRITON_P_HIF8=0

# vllm serve /mnt/share/weight/dsk_v4-flash-w8a8_mxfp-smooth-0707-full
vllm serve /mnt/share/weight/DeepSeek-V4-Flash \
  --max_model_len 135000 \
  --safetensors-load-strategy 'prefetch' \
  --max-num-batched-tokens 4096  \
  --served-model-name dsv \
  --gpu-memory-utilization 0.9 \
  --enable-expert-parallel \
  --async-scheduling \
  --max-num-seqs 64 \
  --port 9007 \
  --block-size 128 \
  --no-enable-prefix-caching \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
  --data-parallel-size 4 \
  --api_server_count 1 \
  --speculative-config '{"num_speculative_tokens": 1,"method": "deepseek_mtp", "enforce_eager": true}' \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/mnt/share/t00970481/vllm-profile", "torch_profiler_with_stack": false}' \
  --additional_config '{"enable_cpu_binding": "True", "multistream_overlap_shared_expert": true, "enable_qkv_pseudo_quant": true, "enable_qkv_pseudo_quant_c128": true, "kv_pseudo_quant_block_size": 16, "kv_pseudo_quant_scale_dtype": "float8_e4m3fn", "kv_pseudo_quant_fp4_format": "c725"}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
  # --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'
  # --compilation-config '{"cudagraph_mode": "PIECEWISE"}'
  # --enforce-eager \
  # --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
       
