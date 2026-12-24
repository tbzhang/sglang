# Fill in or export BENCH_CACHE, VENV and BASE before sourcing.
export BENCH_CACHE=${BENCH_CACHE:-<benchmark-cache-dir>}
export VENV=${VENV:-<venv-dir>}
export PATH="$VENV/bin:$PATH"
export LD_LIBRARY_PATH="$VENV/lib/python3.12/site-packages/nvidia/nvshmem/lib:$VENV/lib/python3.12/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export HF_HOME="$BENCH_CACHE/hf" TRITON_CACHE_DIR="$BENCH_CACHE/triton" SGLANG_JIT_CACHE_DIR="$BENCH_CACHE/jit" FLASHINFER_WORKSPACE_BASE="$BENCH_CACHE/flashinfer"
export PYTHONPATH="${BASE:?Set BASE to the baseline tree}/python"
