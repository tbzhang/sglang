"""Run with the candidate on PYTHONPATH. Compare automatic dispatch to original tables."""

import json
import sys
from pathlib import Path
import torch
import sweep as sw
import sglang

cfg = Path(sglang.__file__).parent / "srt/layers/moe/moe_runner/triton_utils/configs"
key = "E=256,N=512,device_name=NVIDIA_H20"
up, down = [
    json.loads((cfg / "triton_3_5_1" / (key + s + ".json")).read_text())
    for s in ("", "_down")
]
new = json.loads((cfg / "triton_3_9_0" / (key + ".json")).read_text())
assert list(new) == list(up) and [k for k in new if up[k] != new[k]] == ["4", "8"]
assert not sw.fp8
for m in range(1, 8193):
    k = min(up, key=lambda k: abs(int(k) - m))
    _, a, b = next(sw.configs(m))
    assert a == new[k] and b == down[k]
    assert (a != up[k]) == (4 <= m <= 12)

with Path(sys.argv[2]).open("x") as f, torch.inference_mode():
    for dtype in (torch.bfloat16, torch.float16):
        w1, w2 = sw.w1.to(dtype), sw.w2.to(dtype)
        for m in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 128, 1024]:
            k = min(up, key=lambda k: abs(int(k) - m))
            x = torch.randn((m + 1, 2048), device="cuda", dtype=dtype)[1:]
            val, ids = (x.float() @ sw.gate.float().T).topk(8)
            p = val.softmax(-1)
            ids = ids.int()

            def call():
                return sw.fused_experts_impl(
                    x,
                    w1,
                    w2,
                    p,
                    ids,
                    filter_expert=False,
                    no_combine=True,
                    no_combine_keep_router_weight=True,
                )

            call()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = call()
            for route in ("gate", "shared", "striped"):
                if route == "shared":
                    ids.copy_(
                        torch.arange(8, device="cuda", dtype=torch.int32).expand(m, 8)
                    )
                elif route == "striped":
                    ids.copy_(
                        torch.arange(m * 8, device="cuda", dtype=torch.int32).reshape(
                            m, 8
                        )
                        % 256
                    )
                with sw.override_config(up[k], down_config=down[k]):
                    ref = call()
                graph.replay()
                assert torch.isfinite(ref).all()
                torch.testing.assert_close(got, ref, atol=0, rtol=0)
                print(
                    json.dumps(
                        dict(
                            model=sw.model.name,
                            dtype=str(dtype),
                            m=m,
                            route=route,
                            shape=list(got.shape),
                            max_abs=0,
                        )
                    ),
                    file=f,
                    flush=True,
                )
print(sw.model.name, "96 passed")
