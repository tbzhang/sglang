import hashlib
import json
import os
import random
import statistics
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
    scoring = case.startswith("score")
    n = 1 if scoring else 48
    sizes = [768, 256, 1024] if scoring else [128] * int(case[-1])
    rng = random.Random(42 + rep)
    ids = [[rng.randrange(100, 15000) for _ in range(t)] for t in sizes]
    body = dict(
        input_ids=ids,
        sampling_params=dict(temperature=0, max_new_tokens=n, ignore_eos=True),
    )
    if case.startswith("samp"):
        body["sampling_params"].update(temperature=0.8, sampling_seed=2026 + rep)
    if scoring:
        ks = {
            "score1": [1, 1, 1],
            "score8": [0, 8, 0],
            "score16": [0, 16, 0],
            "scoreFull": [16, 16, 16],
            "scoreGap": [16, 0, 16],
            "scoreHalf": [0, 0, 16],
        }[case]
        body.update(return_logprob=True, logprob_start_len=0, top_logprobs_num=ks)
    start = time.perf_counter()
    res = post("/generate", body)
    elapsed = (time.perf_counter() - start) * 1000
    data = res.json()
    data = data if isinstance(data, list) else [data]
    assert len(data) == len(sizes)
    tokens = []
    scores = []
    for j, x in enumerate(data):
        m = x["meta_info"]
        out = x["output_ids"]
        assert (
            len(out) == n
            and m["prompt_tokens"] == sizes[j]
            and not m.get("cached_tokens", 0)
        )
        tokens.append(out)
        if scoring:
            lp = m["input_token_logprobs"]
            top = m.get("input_top_logprobs")
            assert len(lp) == sizes[j]
            if ks[j]:
                assert len(top) == sizes[j] and len(top[-1]) == ks[j]
            scores.append(
                [lp, top, m.get("output_token_logprobs"), m.get("output_top_logprobs")]
            )
    return dict(
        case=case,
        rep=rep,
        ms=elapsed,
        batch=len(ids),
        ids=tokens,
        scores=hashlib.sha256(json.dumps(scores).encode()).hexdigest()[:24],
    )


cases = ["b1", "b8", "score16", "score8", "score1"]
if label[1] in "DX":
    cases = ["samp1", "samp8", "b1"]
profile_cases = ["samp8"] if label[1] in "DX" else ["b1", "score16"]
if label[1] in "BC":
    cases = ["score16", "scoreFull", "scoreGap", "scoreHalf"]
    profile_cases = []
times = {c: [] for c in cases}
with (root / f"{label}.jsonl").open("x") as f:
    for rep in range(-2, 30 if label[1] in "BC" else 10):
        random.Random(150 + rep).shuffle(cases)
        for c in cases:
            row = run(c, rep)
            print(json.dumps(row), file=f, flush=True)
            if rep >= 0:
                times[c].append(row["ms"])
        print(
            label,
            rep,
            {k: round(statistics.median(v), 2) for k, v in times.items() if v},
            flush=True,
        )
if not os.environ.get("NO_TRACE"):
    for c in profile_cases:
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
