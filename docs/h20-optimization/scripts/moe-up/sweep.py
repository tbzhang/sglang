"""Screen existing Triton MoE knobs using actual checkpoint weights, synthetic activations."""

import json
import random
import statistics
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts_impl
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    try_get_optimal_moe_config,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

model = Path(sys.argv[1]).resolve()
fp8 = model.name.endswith("FP8")
set_global_server_args_for_scheduler(
    ServerArgs(model_path=str(model), tp_size=1, trust_remote_code=fp8)
)
torch.manual_seed(42)
torch.set_num_threads(6)
index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
prefix = "model.language_model.layers.0.mlp."
shards = {
    f: safe_open(model / f, framework="pt", device="cpu")
    for f in set(v for k, v in index.items() if k.startswith(prefix))
}


def weight(name):
    k = prefix + name
    return shards[index[k]].get_tensor(k)


def pack(names, suffix):
    return torch.stack(
        [
            torch.cat([weight(f"experts.{e}.{n}_proj.{suffix}") for n in names])
            for e in range(256)
        ]
    ).cuda()


gate = weight("gate.weight").cuda()
if fp8:
    w1 = pack(["gate", "up"], "weight")
    w2 = pack(["down"], "weight")
    kwargs = dict(
        use_fp8_w8a8=True,
        block_shape=[128, 128],
        w1_scale=pack(["gate", "up"], "weight_scale_inv"),
        w2_scale=pack(["down"], "weight_scale_inv"),
    )
else:
    w1 = weight("experts.gate_up_proj").cuda()
    w2 = weight("experts.down_proj").cuda()
    kwargs = {}
flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)


def configs(m):
    a, (b, _) = try_get_optimal_moe_config(
        w1.shape,
        w2.shape,
        8,
        "fp8_w8a8" if fp8 else None,
        m,
        block_shape=kwargs.get("block_shape"),
        return_down_config=True,
    )
    b = b or a
    yield "base", a, b
    if len(sys.argv) > 3:
        assert not fp8
        for bn, bk, stages, group in [
            (64, 128, 4, 1),
            (64, 64, 3, 1),
            (128, 128, 3, 1),
            (128, 64, 3, 1),
            (128, 64, 4, 32),
            (128, 64, 4, 1),
            (64, 128, 3, 32),
            (64, 64, 4, 1),
        ]:
            c = dict(
                a,
                BLOCK_SIZE_N=bn,
                BLOCK_SIZE_K=bk,
                num_stages=stages,
                GROUP_SIZE_M=group,
                USE_TMA=True,
            )
            yield f"tma_{bn}_{bk}_{stages}_{group}", c, b
        return
    yield "toggle_down", a, dict(b, USE_TMA=not b.get("USE_TMA", False))
    for bn, bk, warps, stages, tma in [
        (32, 128, 2, 4, False),
        (32, 128, 1, 5, False),
        (32, 64, 2, 4, False),
        (64, 128, 4, 4, True),
        (128, 128, 4, 3, True),
        (64, 64, 2, 4, False),
        (64, 128, 4, 5, False),
        (128, 128, 4, 3, False),
        (64, 64, 4, 3, True),
        (128, 64, 4, 3, True),
    ]:
        c = dict(
            BLOCK_SIZE_M=16,
            BLOCK_SIZE_N=bn,
            BLOCK_SIZE_K=bk,
            GROUP_SIZE_M=1,
            num_warps=warps,
            num_stages=stages,
            USE_TMA=tma,
        )
        tag = f"{bn}_{bk}_{warps}_{stages}_{int(tma)}"
        if c != a:
            yield "up_" + tag, c, b
        if c != b and warps >= 2:
            yield "down_" + tag, a, c


def screen(m, out):
    def inputs():
        x = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)
        scores, ids = (x @ gate.T).float().topk(8)
        return x, scores.softmax(-1), ids.int()

    x, p, i = inputs()

    def call():
        return fused_experts_impl(
            x,
            w1,
            w2,
            p,
            i,
            filter_expert=False,
            no_combine=True,
            no_combine_keep_router_weight=True,
            **kwargs,
        )

    reference = call()
    assert torch.isfinite(reference).all()
    graphs = {}
    for name, up, down in configs(m):
        with override_config(up, down_config=down):
            test = call()
            delta = (reference.float() - test.float()).abs()
            if not torch.equal(reference, test):
                print(
                    json.dumps(
                        dict(
                            m=m,
                            name=name,
                            max_diff=delta.max().item(),
                            unequal=int((delta != 0).sum()),
                            up=up,
                            down=down,
                        )
                    ),
                    file=out,
                    flush=True,
                )
                continue
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                result = call()
            g.replay()
            torch.testing.assert_close(result, reference, atol=0, rtol=0)
            graphs[name] = (up, down, g, result, [])
    events = []
    for rep in range(-3, 40):
        for target, value in zip((x, p, i), inputs()):
            target.copy_(value)
        names = list(graphs)
        random.Random(42 + rep).shuffle(names)
        for name in names:
            _, _, g, result, samples = graphs[name]
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            flush.zero_()
            start.record()
            g.replay()
            end.record()
            if rep >= 0:
                events.append((samples, start, end))
        if rep in (0, 10, 39):
            for name, (up, down, _, result, _) in list(graphs.items()):
                ref = graphs["base"][3]
                if not torch.equal(result, ref):
                    delta = (result.float() - ref.float()).abs()
                    print(
                        json.dumps(
                            dict(
                                m=m,
                                name=name,
                                rep=rep,
                                max_diff=delta.max().item(),
                                unequal=int((delta != 0).sum()),
                                up=up,
                                down=down,
                            )
                        ),
                        file=out,
                        flush=True,
                    )
                    del graphs[name]
    torch.cuda.synchronize()
    for samples, start, end in events:
        samples.append(1000 * start.elapsed_time(end))
    ranking = []
    for name, (up, down, g, result, samples) in graphs.items():
        median = statistics.median(samples)
        print(
            json.dumps(dict(m=m, name=name, up=up, down=down, us=samples, p50=median)),
            file=out,
            flush=True,
        )
        ranking.append((round(median, 3), name))
    print(model.name, m, ranking[0], sorted(ranking)[:4], flush=True)


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as out, torch.inference_mode():
        for m in list(map(int, sys.argv[3:])) or [1, 2, 4, 8]:
            screen(m, out)
