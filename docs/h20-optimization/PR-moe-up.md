# [Perf] [NVIDIA] moe: Tune H20 Triton gate-up for E=256, N=512 at small decode batches

## Motivation

On an NVIDIA H20 with Triton 3.9.0, Qwen3.6-35B-A3B and Qwen3.5-35B-A3B at TP1 fall back to the unquantized Triton 3.5.1 MoE tables. The down projection already opts into TMA; the gate-up projection does not. In one eight-sequence, multi-topic decode trace of Qwen3.6, gate-up took 150.26 ms across 1,880 calls. This targets that projection, not the block-FP8 tables from #56573.

## Modifications

Add one file under `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_9_0/`: `E=256,N=512,device_name=NVIDIA_H20.json`.

- Preserve all 18 existing lookup anchors to avoid nearest-neighbor spillover. Only two entries differ from the fallback table.
- M=4: keep BM/BN/BK=16/64/64, enable weight TMA and use three stages instead of four.
- M=8: change 16/64/64 to 16/64/128, use four stages instead of three and enable weight TMA. This halves the number of K tiles for hidden size 2048. Both entries use four warps and group size one.
- No changes to the down table, kernels, accumulation, routing, server flags or quantized tables. Actual lookup differences are M=4–12 inclusive; M is the dispatched row count, which can be a CUDA graph bucket rather than request concurrency.

The key is shared by BF16 and FP16 and does not encode hidden size or top-k. Other Triton versions without an exact table may also pick this file through newest-version fallback. Only Triton 3.9.0 on H20 was benchmarked.

## Accuracy Tests

- 9 passed: `test/registered/unit/layers/moe/{test_moe_triton_config_fallback,test_fused_moe_override_down_config,test_deterministic_moe_config}.py`.
- Checked automatic up/down lookup for every M from 1 to 8192 against the fallback tables. Only the expected up entries changed.
- 192/192 exact per-route comparisons (including 108 in changed buckets): first-layer weights from both checkpoints, BF16 and cast FP16, M=1–13,16,128,1024, three routing patterns, offset-contiguous input, candidate graph replay against original config eager execution. Synthetic activations, no final reduction in this component check. No FP16 serving performance claim.
- Fixed input IDs: 640/640 matching generated sequences for the multi-topic workload, 768/768 for the BF16 random-ID/control matrix. Greedy sampling, not deterministic mode. This is not a model quality suite.
- Separate **online text-tokenization diagnostic** with routed-expert capture enabled: 116/128 and 124/128 exact matches, respectively. Logs show split admissions (e.g. 1+7 versus 2+6); the cause of these differences is not isolated. That lane is not used as equivalence or speed evidence. With pretokenized inputs and capture disabled, the logs confirm all eight sequences entered prefill together.

## Speed Tests and Profiling

Base `215710f142` vs. base + this file only. One H20 96 GB, TP1, driver 535.161.08, PyTorch 2.15.0+cu132, Triton 3.9.0, FlashInfer 0.7.7 (not the repo pin 0.7.8), Transformers 5.19.0, sglang-kernel 0.4.12. Text path, BF16, FA3, CUDA graph decode buckets 1/2/4/8, no prefill graph or prefix reuse.

Run each source separately, using the same model directory within each pair:

```bash
PYTHONPATH="$TREE/python" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 \
  python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port 32961 \
  --tp-size 1 --random-seed 42 --disable-radix-cache --max-running-requests 8 \
  --cuda-graph-max-bs-decode 8 --disable-prefill-cuda-graph --chunked-prefill-size 8192 \
  --context-length 4096 --max-total-tokens 16384 --mem-fraction-static 0.9 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16
```

One synchronous native `/generate` batch per request. Eight short raw prompts about programming, science, music, math, writing, databases, cooking and astronomy, in English and Chinese. Only the example number changes across repetitions. Tokenize offline without special tokens; 21–26 input IDs per sequence, 179 or 187 per batch. `temperature=0`, `max_new_tokens=48`, `ignore_eos=true`. HTTP wall time includes response receipt but not client JSON decoding. Sum of generated tokens divided by sum of elapsed time, not open-loop capacity or decode-only throughput. No trimming. Profiles collected separately after timing.

Two restarts per side, 3 warmup + 20 timed batches per launch. Pool 40 batches per side for median/nearest-rank p95. Each checkpoint has two independent runs per side, not 40 independent runs.

| Checkpoint | Order | p50 ms A → B | p50 reduction | p95 ms A → B | output tok/s A → B |
|---|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | ABBA | 439.91 → 414.75 | 5.72% | 445.89 → 418.29 | 876.39 → 928.33 |
| Qwen3.5-35B-A3B | BAAB | 439.12 → 414.85 | 5.53% | 447.95 → 420.07 | 874.14 → 926.01 |

Per-pair p50 reductions: 5.78% / 5.54% and 5.79% / 5.41%. Baseline-to-baseline p50 differences were 0.08% and 0.21%. One profiled batch per side, 47 decode steps × 40 layers per projection:

| Checkpoint | Decode gate-up GPU ms A → B | Decode down GPU ms A → B | Prefill gate-up GPU ms A → B |
|---|---:|---:|---:|
| Qwen3.6 | 150.263 → 127.562 | 63.759 → 63.857 | 8.178 → 8.172 |
| Qwen3.5 | 156.147 → 130.227 | 65.136 → 65.268 | 8.472 → 8.466 |

Both gate-up decode grids remained at 1024 CTAs; reported shared memory changed from 20,480 to 61,464 bytes. Logs show the new versioned config and up TMA. GPU durations are not additive wall-clock savings.

**Workload sensitivity.** With random input IDs (128→48, 12 measured batches per restart, 2 restarts per side), batch-4 / batch-8 p50 dropped 1.30% / 1.39% for Qwen3.6 and 0.92% / 0.47% for Qwen3.5. Qwen3.5 batch-8 baseline drift was 1.86%; no reliable improvement there. Unchanged batch-1 controls varied by +0.25% / −0.05% in latency reduction. A separate routing diagnostic suggests more expert reuse with random IDs, especially for Qwen3.5. Input length, text and admission differed, so this is not a causal isolation. Qwen4-35B-A3B-FP8 is a non-hit control (batch-8 p50 428.55 → 429.98 ms, one run per side); only 61/180 full random-ID generations matched across restarts despite matching first tokens. No FP8 speed or equivalence claim.

## Checklist

- [x] Verify dispatch, run related unit tests and provide workload-specific speed and output checks.
- [ ] Attach portable client/fixtures and sanitized per-run CSVs; do not publish local paths or raw server logs.
- [ ] Recheck the pinned dependency environment, online tokenization variance, and other hidden sizes/top-k sharing this key.
- [ ] Run upstream pre-commit and CI; confirm config-only contribution and test requirements with reviewers.
