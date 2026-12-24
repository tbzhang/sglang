"""Summarize independent launches; compare responses by workload and input seed."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def save(file, rows):
    with (root / file).open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


runs = {}
summary = []
for p in sorted(root.glob("[qo][AMLDXBC][0-9].jsonl")):
    label = p.stem
    groups = defaultdict(dict)
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r["rep"] >= 0:
            assert r["rep"] not in groups[r["case"]]
            groups[r["case"]][r["rep"]] = r
    count = 30 if label[1] in "BC" else 10
    if not groups or not all(len(g) == count for g in groups.values()):
        print("incomplete", label)
        continue
    runs[label] = groups
    for case, g in sorted(groups.items()):
        ms = [i["ms"] for i in g.values()]
        num = sum(len(o) for row in g.values() for o in row["ids"])
        summary.append(
            dict(
                label=label,
                case=case,
                batches=len(ms),
                sequences=sum(i["batch"] for i in g.values()),
                min_ms=round(min(ms), 3),
                median_ms=round(median(ms), 3),
                p95_ms=round(sorted(ms)[(95 * len(ms) - 1) // 100], 3),
                max_ms=round(max(ms), 3),
                tokens_per_s=round(
                    (2048 * len(ms) if case.startswith("score") else num)
                    * 1000
                    / sum(ms),
                    2,
                ),
                token_basis="input" if case.startswith("score") else "output",
            )
        )
save("runs.csv", summary)
comparisons = []
for label, groups in runs.items():
    anchor = label[0] + (
        "B1" if label[1] in "BC" else "D1" if label[1] in "DX" else "A1"
    )
    if label == anchor:
        continue
    for case, g in sorted(groups.items()):
        base = runs[anchor][case]
        assert set(base) == set(g)
        pairs = [(base[i], g[i]) for i in g]
        ids = [
            (a, b) for x, y in pairs for a, b in zip(x["ids"], y["ids"], strict=True)
        ]
        comparisons.append(
            dict(
                base=anchor,
                other=label,
                case=case,
                sequences=len(ids),
                identical_sequences=sum(a == b for a, b in ids),
                identical_first_tokens=sum(a[0] == b[0] for a, b in ids),
                identical_score_batches=sum(
                    x["scores"] == y["scores"] for x, y in pairs
                )
                if case.startswith("score")
                else "",
                paired_delta_median_ms=round(
                    median(x["ms"] - y["ms"] for x, y in pairs), 3
                ),
            )
        )
save("comparisons.csv", comparisons)
traces = []
for p in sorted(root.glob("[qo]*-*/*.gz")):
    events = json.load(gzip.open(p))["traceEvents"]
    groups = defaultdict(list)
    for e in events:
        if e.get("cat") != "kernel":
            continue
        name = e["name"]
        if "mbtopk::" in name:
            key = "mbtopk"
        elif (
            name == "_moe_sum_reduce_kernel"
            or "logsumexp" in name
            or "softmax" in name.lower()
        ):
            key = name[:90]
        else:
            continue
        groups[key].append(e)
    for key, es in sorted(groups.items()):
        ref = next((i for i in es if "gatherTopK" in i["name"]), es[0])
        traces.append(
            dict(
                label=p.parent.name,
                kernel=key,
                count=len(es),
                sum_us=round(sum(i["dur"] for i in es), 3),
                median_us=round(median(i["dur"] for i in es), 3),
                example_grid=ref["args"].get("grid"),
                example_block=ref["args"].get("block"),
            )
        )
save("kernels.csv", traces)
for m in "qo":
    for case in sorted(runs[m + "A1"]):
        values = {
            row["label"][1:]: row["median_ms"]
            for row in summary
            if row["case"] == case and row["label"][0] == m and row["label"][1] in "AML"
        }
        print(m, case, values, end=" ")
        if all(k in values for k in ["A1", "A2", "L1", "L2"]):
            a = (values["A1"] + values["A2"]) / 2
            b = (values["L1"] + values["L2"]) / 2
            print(f"A={a:.3f} L={b:.3f} drop={(a - b) / a * 100:.2f}%")
        else:
            print()
