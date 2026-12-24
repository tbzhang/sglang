"""Launch an isolated source snapshot, measure native HTTP requests and stop it."""

import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import requests
import secrets

os.environ["BENCH_ADMIN"] = secrets.token_urlsafe(32)

ROOT = Path(__file__).resolve().parent
label, source, checkpoint = sys.argv[1:4]
model = Path(checkpoint).name
port = 32961
url = f"http://127.0.0.1:{port}"
cache = Path(os.environ["BENCH_CACHE"]).resolve()
site = Path(sys.prefix) / "lib/python3.12/site-packages/nvidia"
env = {
    k: v
    for k, v in os.environ.items()
    if not k.startswith(("SGLANG_", "SGL_", "QSA_", "OTEL_"))
}
env.update(
    SGLANG_ADMIN_API_KEY=env.pop("BENCH_ADMIN"),
    PYTHONPATH=str(Path(source).resolve() / "python"),
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONNOUSERSITE="1",
    CUDA_VISIBLE_DEVICES="0",
    OMP_NUM_THREADS="8",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HOME=str(cache / "hf"),
    TRITON_CACHE_DIR=str(cache / "triton"),
    SGLANG_JIT_CACHE_DIR=str(cache / "jit"),
    FLASHINFER_WORKSPACE_BASE=str(cache / "flashinfer"),
    LD_LIBRARY_PATH=f"{site}/nvshmem/lib:{site}/cudnn/lib:"
    + env.get("LD_LIBRARY_PATH", ""),
    PATH=sys.prefix + "/bin:" + env["PATH"],
)
args = [
    "--model-path",
    str(Path(checkpoint).resolve()),
    "--host",
    "127.0.0.1",
    "--port",
    str(port),
    "--tp-size",
    "1",
    "--random-seed",
    "42",
    "--disable-radix-cache",
    "--max-running-requests",
    "8",
    "--cuda-graph-max-bs-decode",
    "8",
    "--disable-prefill-cuda-graph",
    "--chunked-prefill-size",
    "8192",
]
if model in {"Qwen3.5-35B-A3B", "Qwen3.6-35B-A3B"}:
    args += "--context-length 4096 --max-total-tokens 16384 --mem-fraction-static 0.9 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16".split()
elif model == "Qwen4-35B-A3B-FP8":
    args += "--trust-remote-code --context-length 12288 --max-total-tokens 98304 --mem-fraction-static 0.83 --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16".split()
else:
    raise ValueError(model)
args += sys.argv[4:]
versions = {
    k: md.version(k)
    for k in ("torch", "triton", "flashinfer-python", "transformers", "sglang-kernel")
}
assert not (ROOT / f"{label}.jsonl").exists()
log = (ROOT / f"{label}.log").open("x")
start = time.monotonic()
proc = subprocess.Popen(
    [sys.executable, "-B", "-u", "-m", "sglang.launch_server", *args],
    env=env,
    cwd=source,
    stdout=log,
    stderr=subprocess.STDOUT,
)
session = requests.Session()
session.trust_env = False
session.headers["Authorization"] = "Bearer " + os.environ["BENCH_ADMIN"]
try:
    while time.monotonic() - start < 600:
        if proc.poll() is not None:
            raise RuntimeError(f"{label} failed: {proc.returncode}")
        try:
            if session.get(url + "/health", timeout=3).ok:
                break
        except (requests.ConnectionError, requests.Timeout):
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
    else:
        raise TimeoutError(label)
    info = session.get(url + "/server_info", timeout=20).json()
    keys = "tp_size page_size attention_backend moe_runner_backend sampling_backend context_length max_running_requests max_total_tokens chunked_prefill_size disable_radix_cache enable_deterministic_inference cuda_graph_config".split()
    (ROOT / f"{label}.json").write_text(
        json.dumps(
            dict(
                args=args,
                versions=versions,
                ready_s=time.monotonic() - start,
                settings={k: info.get(k) for k in keys},
            ),
            indent=2,
        )
    )
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "measure.py"), label, url],
        check=True,
        timeout=900,
    )
finally:
    if proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=100)
    log.close()
    path = Path(log.name)
    lines = path.read_text().splitlines(keepends=True)
    path.write_text(
        "".join(
            line
            for line in lines
            if not any(
                key in line
                for key in ("server_args={", "admin_api_key", "Authorization:")
            )
        )
    )
