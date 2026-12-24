# 其余 SGLang 优化实验：思路与结果

本文件记录除「混合 Prompt Top-K 裁边」与「MoE 上投影配置」之外的本地探索，包括已收敛的负结果、未完成项和待验证候选代码。基线均为上游 `215710f142`，单卡 NVIDIA H20，TP1。相关补丁见 [patches/](patches/)，不打打分补丁的实验数据见 [results/logprob-runs.csv](results/logprob-runs.csv)、[results/logprob-comparisons.csv](results/logprob-comparisons.csv) 与 [results/logprob-kernels.csv](results/logprob-kernels.csv)。

## 1. QSA 长 prefill 分块配置（候选，未测速）

改动位于 `python/sglang/srt/layers/attention/qsa/sparse_attn.py` 的 `sparse_gqa_fwd_interface_triton`：在现有 `_get_best_config(total_q)` 之后增加一个窄条件分支，仅当 `2048 <= total_q <= 8192`、16 个 Q 头 / 2 个 KV 头、`head_dim=256`、BF16、`indices.shape[-1]==2051`、非 batch-invariant 模式且设备为 `NVIDIA H20` 时，把 `block_n, warps, stages` 设为 `64, 4, 2`；分页/分块路径和 batch-invariant 的归约顺序保持原配置。

配套在 `test/registered/kernels/ops/attention/qsa/test_qsa.py` 增加 `test_qsa_long_prefill_matches_reference`：构造 `n=2048` 的 BF16 Q/K/V 因果索引，逐行与 eager FP32 参考 attention 对拍（`rtol=0.02, atol=0.008`）。

补丁：[patches/qsa-long-prefill.patch](patches/qsa-long-prefill.patch)。**状态**：仅有代码与数值正确性测试，没有端到端 HTTP 或 kernel 测速，不建议直接投稿。

## 2. MoE 归约小批特化 M1（收益小，不单独投稿）

思路：在 `_moe_sum_reduce_kernel` 增加 `STATIC_K` 编译期常量并按固定 K 展开循环；当 BF16、支持 PDL、`token_num <= 32`、`topk_num ∈ {6,8,10}`、`1024 <= hidden_dim <= 4096` 时，由 2048 列/16 warps 改为 512 列/4 warps，保留 FP32 顺序累加与原缩放位置，仅做一次候选启动。补丁：[patches/moe-sum-reduce.patch](patches/moe-sum-reduce.patch)，含新增单测 `test_moe_sum_reduce_triton.py`。

每条序列 128 输入 + 48 输出；B1 的 47 次 decode 分别命中 40 和 11 个 MoE 层，block 从 512 线程降到 128，Qwen4 网格 1→4、OCR 1→3。带 PDL 的计时包含等待前序计算的时间，-kernel 时间之和不能当作可省墙钟时间。

| 模型 | B1 基线两次中位数 / M1 (ms) | B8 基线两次中位数 / M1 (ms) | B1 归约累计 GPU 时间 |
|---|---|---|---|
| Qwen4-35B-A3B-FP8 | 356.379、354.344 / 354.174 | 434.225、430.983 / 429.534 | 1,880 次，11.575 → 10.591 ms |
| DeepSeek-OCR BF16 文本 | 67.663、67.863 / 67.201 | 89.251、89.530 / 88.609 | 517 次，4.494 → 4.096 ms |

对两次基线中位数均值，M1 的 B1/B8 改善均不足 1%；GPU 单独同输入比较 70/70 相等，5 个单测通过。Qwen4 90 条贪心长序列中，A1 对 A2 仅 26 条完全一致、A1 对 M1 为 29 条，首 token 均一致，不能以不稳定基线证明 MoE 端到端等价；OCR 对照均为 90/90。结论：收益小且只有一次候选启动，暂不单独投稿。

## 3. 确定性 Softmax 原地写（未完成模型 A/B）

`python/sglang/srt/layers/sampler.py` 中，当 `logits.is_cuda and logits.is_contiguous()` 时用 `torch.softmax(logits, dim=-1, out=logits)` 替代 `logits[:] = torch.softmax(...)`，省掉一次拷贝。补丁：[patches/softmax.patch](patches/softmax.patch)。

9 组 GPU 运算结果相等，既有 6 项采样测试通过（CPU 用例不证明 CUDA 分派）。普通贪心路径不执行这一分支。确定性模式基线首先拒绝 FlashInfer GDN prefill；改两端为 Triton 后首次图捕获耗时 511.46 秒触发健康检查超时，放宽等待后未修改基线仍在 `qsa/kernel.py` 的 FlashInfer `top_k_ragged_transform` 报 `input must be contiguous`。3 次失败均保留在本地日志中（未随本分支公开）；未执行候选服务，也不改 QSA 以掩盖基线问题。建议独立验证 FlashInfer 0.7.8 与非连续布局后再继续。

## 4. FlashInfer Radix Top-K 语义对照（不采用）

在 256×248320、前 32 列同分、K=16 的输入上比较 FlashInfer Radix 与 PyTorch：分值一致，但返回的 top-k ID 顺序不同。结果：[results/radix.json](results/radix.json)。不以替换 tie 排序语义换取速度。Qwen4 PLE 只覆盖特定层/卸载方式，本轮未做 PLE 投影或文件后端改造。

## 5. `moe_sum_add_shared` 新增单测

`test/registered/kernels/ops/moe/test_moe_sum_add_shared.py` 针对 `moe_sum_add_shared` 补充两类检查：一是用刻意构造的 tie（`1` 与 `1/256`，残差 `-1`）区分「先舍入 routed 和再加残差」与「加完再舍入」；二是 CUDA Graph 捕获后更新输入并 replay，验证输出跟随新输入且残差不被原地修改。补丁：[patches/moe-sum-add-shared-test.patch](patches/moe-sum-add-shared-test.patch)。
