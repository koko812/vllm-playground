export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export TORCHINDUCTOR_DISABLE=1
export HF_HUB_ENABLE_HF_TRANSFER=0

uv run lm_eval \
  --model vllm \
  --model_args "pretrained=Qwen/Qwen2.5-0.5B,tensor_parallel_size=1,data_parallel_size=1,dtype=auto,gpu_memory_utilization=0.7,max_model_len=2048" \
  --tasks lambada_openai \
  --batch_size auto
