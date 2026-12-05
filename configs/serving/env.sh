unset HF_HUB_ENABLE_HF_TRANSFER
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="$HOME/hf_cache"
export VLLM_CACHE_ROOT="$HOME/vllm_cache"
export HF_XET_HIGH_PERFORMANCE=1

if [ -f "$HOME/.hf_env" ]; then
  source "$HOME/.hf_env"
fi
export VLLM_USE_FLASHINFER_SAMPLER=0
