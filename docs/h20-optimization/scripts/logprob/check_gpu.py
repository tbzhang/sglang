"""Compare the unmodified and candidate GPU functions using identical inputs."""

import importlib.util
import json
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parent
base = Path(sys.argv[1])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


moe = "python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
lp = "python/sglang/srt/layers/logprob_processor.py"
a = load("moe_original", base / moe)
b = load("moe_candidate", base / "moe" / moe)
l = load("lp_original", base / lp)
r = load("lp_candidate", base / "lp" / lp)
torch.manual_seed(42)
results = []
for k, h in [(6, 1280), (8, 2048), (10, 2560), (8, 4096), (5, 1025)]:
    for m in [1, 2, 4, 8, 16, 32, 33]:
        x = torch.randn((m, k, h), device="cuda", dtype=torch.bfloat16)
        x[:, :, ::7] *= 128
        for scale in [1.0, 1.25]:
            y = torch.empty((m, h), device=x.device, dtype=x.dtype)
            z = torch.empty_like(y)
            a.moe_sum_reduce_triton(x, y, scale)
            b.moe_sum_reduce_triton(x, z, scale)
            results.append(
                dict(
                    kind="moe",
                    shape=list(x.shape),
                    scale=scale,
                    equal=torch.equal(y, z),
                )
            )
for v in (129280, 151936, 248320):
    for m in [1, 8, 128]:
        x = torch.randn((m, v), device="cuda")
        x[:, 1:9] = -torch.inf
        x.div_(torch.rand((m, 1), device="cuda") + 0.25)
        y = x.clone()
        z = x.clone()
        y[:] = torch.softmax(y, dim=-1)
        torch.softmax(z, dim=-1, out=z)
        results.append(
            dict(kind="softmax", shape=list(x.shape), equal=torch.equal(y, z))
        )
    for n in (1, 8, 128, 256):
        for ties in (False, True):
            x = torch.randn((512, v), device="cuda")
            if ties:
                x[:, :32] = 20
            norm = l.compute_row_log_normalizer(x)

            def extract(mod):
                vals = []
                idx = []
                split = mod.get_top_logprobs_chunk(
                    x,
                    [0, 16, 0],
                    [128, n, 384 - n],
                    vals,
                    idx,
                    0,
                    log_normalizer=norm,
                    copy_to_pinned_cpu=True,
                )
                torch.cuda.synchronize()
                return split, vals, idx

            av = extract(l)
            bv = extract(r)
            equal = av[0] == bv[0] and all(
                torch.equal(p, q)
                for aa, bb in zip(av[1:], bv[1:], strict=True)
                for u, w in zip(aa, bb, strict=True)
                for p, q in zip(u, w, strict=True)
            )
            results.append(dict(kind="score", vocab=v, rows=n, ties=ties, equal=equal))

(root / "gpu-check.json").write_text(json.dumps(results, indent=2))
for name in ["moe", "softmax", "score"]:
    group = [x for x in results if x["kind"] == name]
    print(name, len(group), "mismatches", [x for x in group if not x["equal"]])
assert all(row["equal"] for row in results)

from sglang.kernels.ops.sampling.topk import radix_topk

scores = torch.zeros((256, 248320), device="cuda")
scores[:, :32] = 20
values, ids = radix_topk(scores, 16)
ref_values, ref_ids = scores.topk(16)
radix = dict(
    equal_values=torch.equal(values, ref_values),
    equal_ids=torch.equal(ids, ref_ids),
    first_row=ids[0].tolist(),
    reference=ref_ids[0].tolist(),
)
(root / "radix.json").write_text(json.dumps(radix, indent=2))
print("radix", radix)
