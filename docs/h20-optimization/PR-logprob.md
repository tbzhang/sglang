# [Perf] logprob: Trim zero-k boundary rows before prompt top-k selection

## Motivation

When one request asks for 16 prompt alternatives and other requests only need their observed-token logprobs, the fallback selects the same 16 alternatives for every scored row. For a 2,048-row chunk with request lengths `[768, 256, 1024]` and `top_logprobs_num=[0, 16, 0]`, 1,792 rows are discarded after selection and readback. Computing the row normalizers for these rows is still necessary; computing top-k is not.

## Modifications

* In `python/sglang/srt/layers/logprob_processor.py`, use existing CPU chunk spans to find the first and last non-empty positive-k range. Slice logits and both per-row normalization terms as views before the unfused top-k. Keep a single selection call even if there are interior zero-k holes.
* Stitch outputs using the original row count, translating indices only for returned alternatives. Preserve `[rows, 0]` placeholders and empty/split sequences. There is no new device-to-host metadata sync, vocabulary-sized gather, flag or dependency.
* Do not change LM head execution, the dense normalizer, sampled logits, candidate selection, fused small-k selection or decode sampling. The optimization targets ordinary mixed prompt scoring with fast input logprobs and non-precomputed top-k (on this CUDA build, k > 8). No claim for homogeneous batches, interior holes alone, or general chat throughput.

## Accuracy Tests

Base: `215710f142`. `test/registered/unit/layers/test_logprob_fast_input.py` adds coverage for zero-row positive-k requests, interior holes, clipped first/last spans and multi-chunk continuations against the log-softmax reference. The following four suites passed (25 tests total, no skips):

```bash
python -m pytest -q test/registered/unit/layers/{test_logprob_fast_input,test_logprob_chunk_stitching,test_input_candidate_selector,test_token_id_rows_logprobs}.py
```

Additional paired checks on H20: identical values and IDs on 24 mixed GPU fixtures (vocab 129280/151936/248320, 1/8/128/256 requested rows, random and forced ties, pinned readback). PyTorch does not guarantee a stable ranking for arbitrary ties. This patch keeps the original selector rather than switching to a different ranking API.

Native `/generate`, fixed token IDs: all 120 measured scoring batches across two models and two candidate launches matched their baseline generated IDs and serialized input/output logprob digests (including alternatives). This is output parity for these requests, not a benchmark of model quality. Qwen4 greedy 48-token continuations varied even across unchanged restarts (26/90 exact across baseline runs, 25/90 and 27/90 for candidate vs first baseline); all first tokens matched. These no-logprob calls do not use the changed path. DeepSeek-OCR text-only continuations matched throughout. No multimodal accuracy or TP>1 claim.

## Speed Tests and Profiling

Single NVIDIA H20, TP=1, Torch 2.15.0+cu132, Triton 3.9.0, FlashInfer 0.7.7, Transformers 5.19.0, sglang-kernel 0.4.12. The local build differs from the repository's FlashInfer 0.7.8 pin. Seed 42; radix cache disabled; prefill graph off; full decode graph up to 8. Qwen4-35B-A3B-FP8 used FA3 and FlashInfer GDN with BF16 state; DeepSeek-OCR used BF16 and Triton attention, text only. Code-only comparisons keep flags fixed within each model. No MoE or sampling patch included.

Non-streaming loopback `/generate`: one serialized HTTP batch, three requests, lengths `[768,256,1024]`, `return_logprob=true`, `logprob_start_len=0`, temperature 0, one output token, EOS ignored. Input IDs are drawn by Python `random.Random(42 + rep).randrange(100,15000)`. Two warmup and ten measured batches per case per server, two fresh launches per revision, base / candidate / candidate / base with a separate MoE experiment between the first two. Average of the two per-launch medians in ms; positive percentages are lower latency. No requests were discarded.

| Model | k per request | Base | Patch | Reduction |
|---|---|---:|---:|---:|
| Qwen4 FP8 | 0,16,0 | 149.631 | 142.072 | 5.05% |
| Qwen4 FP8 | 0,8,0 | 141.216 | 142.174 | -0.68% |
| Qwen4 FP8 | 1,1,1 | 142.276 | 142.286 | -0.01% |
| DeepSeek-OCR | 0,16,0 | 38.826 | 34.734 | 10.54% |
| DeepSeek-OCR | 0,8,0 | 34.226 | 34.313 | -0.25% |
| DeepSeek-OCR | 1,1,1 | 35.157 | 35.158 | ~0% |

Separate GPU traces, one batch per version after timing: summed `mbtopk::` kernel durations fell from 8.865 to 1.287 ms on Qwen4 and 4.712 to 0.767 ms on DeepSeek-OCR. The prompt `gatherTopK` grid shrank from 32768 to 4096 and 16384 to 2048 blocks respectively. Same number of `mbtopk` launches; less work per launch. Times are not additive with wall time.

**Tail caveat:** both Qwen4 candidate launches in the mixed workload had bursts of slow requests including unchanged controls. Across the 20 measured `[0,16,0]` batches per revision, nearest-rank p95 was 150.71 vs 221.80 ms, and aggregate input tokens divided by total HTTP time fell from 13,675 to 12,558 tokens/s. The cause is not established. DeepSeek-OCR p95 was 39.39 vs 35.20 ms and the same rate rose from 52,678 to 58,943 tokens/s. These are closed-loop batch measurements, not fixed-QPS SLA goodput.

### Independent scoring-only follow-up

One new launch per revision, logs written to local disk for both, 2 warmups then 30 timed batches per layout, shuffled within each round. Same Qwen4 weights, HTTP boundary, lengths and flags. The additional 120 paired batch outputs matched exactly by IDs and logprob digests. All 128 batches per server including warmups ran as 3 sequences / 2048 uncached tokens. This is a separate experiment, not a replacement for the mixed-run data.

| k per request | Rows selected (base → patch) | Median ms | p95 ms | Input tokens/s |
|---|---:|---:|---:|---:|
| 0,16,0 | 2048 → 256 | 151.381 → 145.822 | 152.711 → 151.707 | 13514 → 13964 |
| 0,0,16 | 2048 → 1024 | 155.349 → 152.874 | 158.542 → 160.006 | 13160 → 13330 |
| 16,0,16 | 2048 → 2048 | 159.376 → 161.620 | 162.273 → 170.869 | 12817 → 12607 |
| 16,16,16 | 2048 → 2048 | 160.965 → 162.917 | 162.442 → 168.335 | 12717 → 12529 |

The sparse-center case improved 3.67% in median latency and 3.34% in rate. Both controls without trimmable rows were slower by 1.2–1.4% at the median. More runs are needed to separate host variation from a possible regression; this is not a blanket throughput win. The previous long-tail burst did not reproduce on this workload. The two runs differ in workload and logging location; neither change alone was isolated.

Reproduce the main case on an idle server using the following native request, with a fresh `random.Random(42 + rep)` per batch and the same sequence of `rep` on both revisions:

```python
import random, statistics, time, requests
s = requests.Session()
ms = []
for rep in range(-2, 10):
    rng = random.Random(42 + rep)
    body = dict(input_ids=[[rng.randrange(100, 15000) for _ in range(n)] for n in (768, 256, 1024)],
                sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True),
                return_logprob=True, logprob_start_len=0, top_logprobs_num=[0, 16, 0])
    t = time.perf_counter()
    r = s.post('http://127.0.0.1:32961/generate', json=body, timeout=180)
    elapsed = 1000 * (time.perf_counter() - t)
    r.raise_for_status()
    assert len(r.json()) == 3
    if rep >= 0:
        ms.append(elapsed)
print(statistics.median(ms), 2048 * len(ms) * 1000 / sum(ms))
```

## Checklist

- [x] Focused regression tests and numerical comparisons.
- [x] Code-only speed comparison with traces and negative controls.
- [x] Ruff format check and `git diff --check` on the changed files.
- [ ] Run upstream CI and confirm tail behavior on an independent host with pinned dependencies.
- [ ] Full pre-commit suite and maintainer review. No user-facing API change.
