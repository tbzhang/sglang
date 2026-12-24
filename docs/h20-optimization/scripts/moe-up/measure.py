import json
import os
import random
import sys
import time
from pathlib import Path

import requests

root = Path(__file__).resolve().parent
label, url = sys.argv[1:]
s = requests.Session()
s.trust_env = False
s.headers["Authorization"] = "Bearer " + os.environ["BENCH_ADMIN"]


def post(route, body):
    r = s.post(url + route, json=body, timeout=180)
    if not r.ok:
        raise ValueError((r.status_code, r.text[:300]))
    return r


def run(case, rep):
    batch = int(case[1:])
    prompt, n = (1024, 1) if case == "p1" else (128, 48)
    rng = random.Random(42 + rep)
    ids = [[rng.randrange(100, 15000) for _ in range(prompt)] for _ in range(batch)]
    body = dict(
        input_ids=ids,
        sampling_params=dict(temperature=0, max_new_tokens=n, ignore_eos=True),
    )
    start = time.perf_counter()
    res = post("/generate", body)
    elapsed = (time.perf_counter() - start) * 1000
    data = res.json()
    data = data if isinstance(data, list) else [data]
    assert len(data) == batch
    tokens = []
    for x in data:
        m = x["meta_info"]
        out = x["output_ids"]
        assert (
            len(out) == n
            and m["prompt_tokens"] == prompt
            and not m.get("cached_tokens", 0)
        )
        tokens.append(out)
    return dict(case=case, rep=rep, ms=elapsed, batch=batch, ids=tokens)


assert s.get(url + "/v1/models", timeout=30).ok
smoke = post(
    "/generate",
    dict(
        input_ids=[100, 101, 102],
        sampling_params=dict(temperature=0, max_new_tokens=3),
        stream=True,
    ),
)
assert "data:" in smoke.text


def diagnostic():
    import base64
    import numpy as np

    prompts = [
        "Write a Python generator for all permutations of a short list. Include an example.",
        "请用通俗的语言解释为什么海边白天和夜晚风向会不同，举一个例子。",
        "Explain how to tune a guitar by ear and how to check each interval.",
        "Give a step-by-step derivation of the area of a circle using integration.",
        "写一段关于秋天清晨的散文，描写公园的色彩和声音。",
        "Design a database schema for a local library and explain your indexing choices.",
        "Create a vegetarian dinner recipe with chickpeas and mushrooms. Include quantities.",
        "Explain the difference between a star and a planet to a ten-year-old.",
    ]
    params = dict(temperature=0, max_new_tokens=48, ignore_eos=True)
    if label[1] == "T":
        from tokenizers import Tokenizer

        checkpoint = Path(json.loads((root / f"{label}.json").read_text())["args"][1])
        tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))

        def batch(rep):
            inputs = [
                tokenizer.encode(
                    f"Example {rep + 3}: {p}\nAnswer:", add_special_tokens=False
                ).ids
                for p in prompts
            ]
            body = dict(input_ids=inputs, sampling_params=params)
            start = time.perf_counter()
            response = post("/generate", body)
            elapsed = (time.perf_counter() - start) * 1000
            data = response.json()
            assert len(data) == 8 and all(
                len(x["output_ids"]) == 48
                and x["meta_info"]["prompt_tokens"] == len(in_ids)
                and not x["meta_info"].get("cached_tokens")
                for x, in_ids in zip(data, inputs)
            )
            return dict(
                rep=rep, ms=elapsed, inputs=inputs, ids=[x["output_ids"] for x in data]
            )

        with (root / f"{label}.jsonl").open("x") as f:
            for rep in range(-3, 20):
                print(json.dumps(batch(rep)), file=f, flush=True)
        if label.endswith("1"):
            post(
                "/start_profile",
                dict(
                    output_dir=str(root / f"{label}-b8"),
                    activities=["GPU"],
                    with_stack=False,
                    record_shapes=False,
                ),
            )
            batch(0)
            post("/stop_profile", {})
        print(label, "done", flush=True)
        return
    with (root / f"{label}.jsonl").open("x") as f:
        for rep in range(-2, 16):
            text = [f"Example {rep + 3}: {p}\nAnswer:" for p in prompts]
            body = dict(text=text, sampling_params=params)
            start = time.perf_counter()
            response = post("/generate", body)
            elapsed = (time.perf_counter() - start) * 1000
            data = response.json()
            assert len(data) == 8 and all(
                len(x["output_ids"]) == 48 and not x["meta_info"].get("cached_tokens")
                for x in data
            )
            print(
                json.dumps(
                    dict(
                        rep=rep,
                        ms=elapsed,
                        ids=[x["output_ids"] for x in data],
                        sizes=[x["meta_info"]["prompt_tokens"] for x in data],
                    )
                ),
                file=f,
                flush=True,
            )
        for kind in ["random", "text"]:
            for rep in range(4):
                rng = random.Random(42 + rep)
                inputs = (
                    dict(
                        input_ids=[
                            [rng.randrange(100, 15000) for _ in range(128)]
                            for _ in prompts
                        ]
                    )
                    if kind == "random"
                    else dict(
                        text=[f"Example {rep + 3}: {p}\nAnswer:" for p in prompts]
                    )
                )
                data = post(
                    "/generate",
                    dict(**inputs, sampling_params=params, return_routed_experts=True),
                ).json()
                assert len(data) == 8
                ids = []
                for x in data:
                    info = x["meta_info"]
                    rows = np.frombuffer(
                        base64.b64decode(info["routed_experts"]), dtype=np.int32
                    ).reshape(-1, 40, 8)
                    assert len(rows) == info["prompt_tokens"] + 47, (
                        rows.shape,
                        info["prompt_tokens"],
                    )
                    ids.append(rows[-47:])
                routes = np.stack(ids, axis=2).reshape(47, 40, 64)
                assert routes.min() >= 0 and routes.max() < 256
                count = 1 + (np.diff(np.sort(routes, axis=-1), axis=-1) != 0).sum(-1)
                print(
                    json.dumps(
                        dict(
                            kind=kind,
                            rep=rep,
                            unique=count.tolist(),
                            ids=[x["output_ids"] for x in data],
                        )
                    ),
                    file=f,
                    flush=True,
                )
                print(label, kind, rep, round(count.mean(), 2), flush=True)


if label[1] in "RT":
    diagnostic()
    sys.exit(0)

cases = ["b1", "b2", "b4", "b8", "p1"]
with (root / f"{label}.jsonl").open("x") as f:
    for rep in range(-2, 12):
        random.Random(150 + rep).shuffle(cases)
        for c in cases:
            print(json.dumps(run(c, rep)), file=f, flush=True)
if not os.environ.get("NO_TRACE"):
    for c in ["b1", "b8"]:
        path = root / f"{label}-{c}"
        post(
            "/start_profile",
            dict(
                output_dir=str(path),
                activities=["GPU"],
                with_stack=False,
                record_shapes=False,
            ),
        )
        run(c, 0)
        post("/stop_profile", {})
print(label, "done", flush=True)
