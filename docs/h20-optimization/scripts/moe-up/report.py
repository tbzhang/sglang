"""Summarize independent launches. No filtering by latency or generated tokens."""

import csv
import gzip
import json
import math
import statistics as st
from pathlib import Path

root = Path(__file__).resolve().parent
cases = ["b1", "b2", "b4", "b8", "p1"]


def save(name, rows):
    if rows:
        with (root / name).open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


def values(rows):
    ms = sorted(x["ms"] for x in rows)
    count = sum(len(seq) for x in rows for seq in x["ids"])
    return dict(
        n=len(ms),
        p50=round(st.median(ms), 4),
        p95=round(ms[math.ceil(len(ms) * 0.95) - 1], 4),
        max_ms=round(ms[-1], 4),
        out_tok_s=round(count * 1000 / sum(ms), 3),
    )


runs = []
comparisons = []
traces = []
for model in ("q", "v", "w", "vT", "wT"):
    natural = model.endswith("T")
    case_list = ["text8"] if natural else cases
    raw = {}
    for f in sorted(root.glob(model + "[AB][0-9].jsonl")):
        tag = f.stem
        meta = json.loads(f.with_suffix(".json").read_text())
        meta.pop("ready_s")
        if not raw:
            baseline = meta
        assert meta == baseline, tag
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        assert len(rows) == (23 if natural else 70)
        raw[tag] = {}
        for c in case_list:
            batch = sorted(
                [x for x in rows if x.get("case", "text8") == c and x["rep"] >= 0],
                key=lambda x: x["rep"],
            )
            assert [x["rep"] for x in batch] == list(range(20 if natural else 12))
            if natural:
                assert all(
                    row["inputs"] == ref["inputs"]
                    for row, ref in zip(batch, raw.get(model + "A1", {}).get(c, batch))
                )
            raw[tag][c] = batch
            runs.append(dict(tag=tag, case=c, **values(batch)))
        for path in sorted(root.glob(tag + "-*/*.gz")):
            events = json.load(gzip.open(path))["traceEvents"]
            moe = sorted(
                [
                    x
                    for x in events
                    if x.get("cat") == "kernel" and x["name"] == "fused_moe_kernel"
                ],
                key=lambda x: x["ts"],
            )
            assert len(moe) == 3840, (path, len(moe))
            for stage, ops in [("prefill", moe[:80]), ("decode", moe[80:])]:
                for offset, kind in enumerate(["up", "down"]):
                    seq = ops[offset::2]
                    grids = sorted(set(x["args"]["grid"][0] for x in seq))
                    shared = sorted(set(x["args"]["shared memory"] for x in seq))
                    traces.append(
                        dict(
                            tag=tag,
                            case=path.parent.name.split("-")[-1],
                            stage=stage,
                            kind=kind,
                            n=len(seq),
                            grid_x=grids,
                            smem=shared,
                            total_ms=round(sum(x["dur"] for x in seq) / 1000, 4),
                        )
                    )
    for c in case_list:
        for ref, alt in [
            ("A1", "B1"),
            ("A2", "B2"),
            ("A1", "A2"),
            ("B1", "B2"),
            ("A", "B"),
        ]:

            def group(s):
                return [
                    row
                    for tag, data in raw.items()
                    if tag.startswith(model + s)
                    for row in data[c]
                ]

            a, b = group(ref), group(alt)
            if not a or len(a) != len(b):
                continue
            assert all(x["rep"] == y["rep"] for x, y in zip(a, b))
            pairs = [(s, t) for x, y in zip(a, b) for s, t in zip(x["ids"], y["ids"])]
            va, vb = values(a), values(b)
            row = dict(
                model=model,
                case=c,
                ref=ref,
                alt=alt,
                n=len(a),
                ref_p50=va["p50"],
                alt_p50=vb["p50"],
                drop_pct=round(100 * (1 - vb["p50"] / va["p50"]), 2),
                ref_p95=va["p95"],
                alt_p95=vb["p95"],
                ref_tps=va["out_tok_s"],
                alt_tps=vb["out_tok_s"],
                tps_pct=round(100 * (vb["out_tok_s"] / va["out_tok_s"] - 1), 2),
                sequences=len(pairs),
                same=sum(s == t for s, t in pairs),
                same_first=sum(s[0] == t[0] for s, t in pairs),
            )
            comparisons.append(row)
            if ref == "A":
                print(*row.values())
save("runs.csv", runs)
save("comparisons.csv", comparisons)
save("traces.csv", traces)

extra = []
for model in "vw":
    paths = [root / f"{model}R{side}.jsonl" for side in "AB"]
    if not all(p.exists() for p in paths):
        continue
    meta = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
    for x in meta:
        x.pop("ready_s")
    assert meta[0] == meta[1]
    a, b = [list(map(json.loads, p.read_text().splitlines())) for p in paths]
    assert len(a) == len(b) == 26
    assert [(x["rep"], x.get("sizes"), x.get("kind")) for x in a] == [
        (x["rep"], x.get("sizes"), x.get("kind")) for x in b
    ]
    same = sum(
        s == t for x, y in zip(a[2:18], b[2:18]) for s, t in zip(x["ids"], y["ids"])
    )
    for tag, rows in zip("AB", (a, b)):
        times = values(rows[2:18])
        for kind in ("random", "text"):
            counts = [
                n
                for x in rows
                if x.get("kind") == kind
                for step in x["unique"]
                for n in step
            ]
            assert len(counts) == 4 * 47 * 40
            extra.append(
                dict(
                    model=model,
                    side=tag,
                    route_case=kind,
                    unique_mean=round(st.mean(counts), 3),
                    unique_p50=st.median(counts),
                    text_same_of_128=same,
                    **{"text_" + k: v for k, v in times.items()},
                )
            )
save("diagnostics.csv", extra)
