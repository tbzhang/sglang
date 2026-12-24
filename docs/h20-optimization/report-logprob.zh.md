# 单卡 H20：哪些 SGLang 优化值得提 PR？

2026-12-23，基线 `215710f142`，独立工作树 `sglang-h20`，分支 `perf/h20-fp8-sequential`。没有提交、推送或创建远程 PR。源仓库的未跟踪测试不在本次代码中。

## 决策

**仅保留混合 Prompt Top-K 裁边，适合先开 Draft PR。** 目标是长输入的 token 打分服务：同一批次大多数请求只要实际 token 的 logprob，少数请求还要候选分布。不是普通聊天提速。两种实际模型、两种精度均看到该布局的中位延迟下降；Qwen4 第一轮长尾和追加复验的负对照尚需在另一台独占主机复验，不能承诺吞吐或 p95 改善。英文稿见 [PR-logprob.md](PR-logprob.md)，独立补丁 [patches/logprob.patch](patches/logprob.patch)。

### 1. 先测小批 MoE 归约（M1），不进入主补丁

思路：BF16、支持 PDL、M≤32、K∈{6,8,10}、H 在 1024～4096 时，2048 列/16 warps 改为 512 列/4 warps，按固定 K 展开，保留 FP32 顺序累加和原缩放位置。仅做一次候选启动。`moe.patch` 包括实现和新增测试，已经从最终工作树撤出。

| 模型 | B1 基线两次中位数 / M1 (ms) | B8 基线两次中位数 / M1 (ms) | B1 归约累计 GPU 时间 A1 → M1 |
|---|---|---|---|
| Qwen4-35B-A3B-FP8 | 356.379、354.344 / 354.174 | 434.225、430.983 / 429.534 | 1,880 次，11.575 → 10.591 ms |
| DeepSeek-OCR BF16 文本 | 67.663、67.863 / 67.201 | 89.251、89.530 / 88.609 | 517 次，4.494 → 4.096 ms |

生成每条为 128 输入 + 48 输出。B1 的 47 次 decode 分别命中 40 和 11 个 MoE 层，block 从 512 线程变 128；Qwen4 网格从 1 变 4，OCR 从 1 变 3。带 PDL 的计时包含等前序计算的时间，不能把 kernel 时间相加当作可省墙钟时间。对两次基线中位数均值，M1 的 B1/B8 改善均不足 1%。GPU 单独同输入比较 70/70 相等，5 个用例通过。Qwen4 90 条贪心长序列，A1 对 A2 仅 26 条完全一致，A1 对 M1 为 29 条，首 token 均一致；不能以不稳定基线证明 MoE 端到端等价。OCR 对照均为 90/90。收益小且只有一次候选启动，暂不建议单独投稿。

### 2. 混合 Prompt Top-K（L1/L2），保留

`sglang-h20/python/sglang/srt/layers/logprob_processor.py:303` 根据已有 CPU 元数据和 `_chunk_rows` 算出首尾真正请求 Top-K 的行。只裁掉两端，logits 与两项归一化量同步切片，不增加全词表 gather。中间空洞不拆分，仍只调用一次 `topk`。零宽结果保留原行数，跨块继续拼接。普通 token 仍用所有行归一化。已有融合小 K、候选选择器与确定性 log-softmax 不切选择区间。测试在 `sglang-h20/test/registered/unit/layers/test_logprob_fast_input.py:196`。

主矩阵：每个模型按 A1（基线）→ M1（仅归约）→ L1 → L2（均仅打分）→ A2（回切基线）顺序，任一时刻一个服务。每次 5 类负载，打乱顺序，分别 2 批预热 + 10 批计时。下表延迟是两次独立启动内各自的中位数再取平均；p95 是合并每版 20 个请求批后按最近秩统计；输入速率是所有输入 token / 所有 HTTP 计时之和，包括尖峰。

| 模型 / Top-16 `[0,16,0]` | 批延迟 ms | 降低 | p95 ms | 输入 token/s | 速率变化 |
|---|---:|---:|---:|---:|---:|
| Qwen4 FP8 | 149.631 → 142.072 | 5.05% | 150.71 → 221.80 | 13,675 → 12,558 | -8.17% |
| DeepSeek-OCR BF16 文本 | 38.826 → 34.734 | 10.54% | 39.39 → 35.20 | 52,678 → 58,943 | +11.89% |

Qwen4 L1 在 rep 4–6、L2 在 rep 6–9 出现成段延迟尖峰，普通生成和小 K 对照也受影响。不能单凭此归因于共享盘、GPU 争用或补丁。首轮 `[0,8,0]` 延迟 Qwen4 +0.68%、OCR +0.25%，`[1,1,1]` 基本不变。B1/B8 没有稳定加速。GPU Trace 的 `mbtopk` 总时长分别从 8.865 → 1.287 ms、4.712 → 0.767 ms；Qwen4 主 `gatherTopK` grid 从 32768 降到 4096。对照详见 [results/logprob-kernels.csv](results/logprob-kernels.csv)。

**独立复验**：保持服务参数不变，改为只跑打分，日志写入本地盘。每版一次新启动，每种布局 2 批预热 + 30 批计时，轮内随机顺序。同样的 3 个请求分别长 768、256、1024，均开启 `return_logprob` 和 `logprob_start_len=0`，每条输出 1 token。每版 128 次请求均命中 3 条同批、2048 输入、0 缓存。两个实验的流量及日志位置同时变化，不能归因于单一因素，不合并数据。

| Qwen4 每条 K | 选择行数 | 中位延迟 ms，B1 → C1 | 延迟降低 | p95 ms | 输入 token/s |
|---|---:|---:|---:|---:|---:|
| 0,16,0 | 2048 → 256 | 151.381 → 145.822 | 3.67% | 152.711 → 151.707 | 13,514 → 13,964 |
| 0,0,16 | 2048 → 1024 | 155.349 → 152.874 | 1.59% | 158.542 → 160.006 | 13,160 → 13,330 |
| 16,0,16 | 不变 | 159.376 → 161.620 | -1.41% | 162.273 → 170.869 | 12,817 → 12,607 |
| 16,16,16 | 不变 | 160.965 → 162.917 | -1.21% | 162.442 → 168.335 | 12,717 → 12,529 |

可裁行越少，收益越小。没有可裁行的两种对照都慢了，不能宣称零回退。下一步先在仓库固定依赖、独占资源上以交替顺序复测；若不可裁布局的回退稳定存在，先缩小分派范围再投稿。任何额外 GPU 同步或分段复制都可能吞掉小批收益。

### 3. 确定性 Softmax（未完成模型 A/B）和 Radix Top-K（不采用）

- `softmax.patch` 将连续 CUDA logits 的 `softmax + copy` 改为 `out=logits`。9 组 GPU 运算结果相等，既有 6 项采样测试通过（CPU 用例不证明 CUDA 分派）。普通贪心路径不执行这一分支。确定性模式基线首先拒绝 FlashInfer GDN prefill；改两端为 Triton 后首次图捕获耗时 511.46 秒，健康检查读超时；放宽等待后，未修改基线仍在 `sglang-h20/python/sglang/srt/layers/attention/qsa/kernel.py:55` 的 FlashInfer `top_k_ragged_transform` 报 `input must be contiguous`。未执行候选服务；不改 QSA 掩盖基线问题。3 次失败均保留在 `qD1*.log`。建议独立验证 FlashInfer 0.7.8 及非连续布局。
- FlashInfer Radix 和 PyTorch 在 256×248320、前 32 列同分、K=16 时分值一致，返回 ID 顺序不同（[results/radix.json](results/radix.json)）。不以替换语义换取速度。Qwen4 PLE 只服务特定层/卸载方式，这轮没有做 PLE 投影或文件后端改造。

## 适用范围与质量

Qwen4 为 FP8，40 层、256 专家选 8、H=2048、V=248320，实际加载日志确认 `quant=fp8`。DeepSeek-OCR 为 BF16，12 层中 11 层 MoE、64 专家选 6、H=1280、V=129280；只测文本 token，非图片 OCR。打分改动在模型共用层，不依赖 MoE，但未实测其他 Dense、TP>1、LoRA、不同 GPU 或生产流量。密集模型是否获益取决于是否命中同一打分路径、词表宽度、实际同批布局及该步骤占比，不按模型名推断。`k=0` 指只要观察 token 的分值，不是完全不打分的对话请求。

12 次成功启动，共 740 个计时 HTTP 批、2,520 条序列，另有 116 个预热批。无计时请求被剔除。240 个打分补丁候选批（主矩阵 120 + 复验 120）的输出 IDs 和四类 logprob 序列化摘要均与参考匹配。额外同输入 GPU 对照 103/103（70 MoE、9 softmax、24 打分，含并列值与异步 D2H）。打分 25 个单测通过。非流式本地 `/generate`，从 HTTP 调用前到收到完整响应，不含客户端 JSON 解码、JIT、启动和采集；没有 TTFT/TPOT、固定到达率、SLA 或 GSM8K 结论。随机 token 回放用于可复现的计算路径与结果比较，不代表语义质量。

## 复跑

工作区根目录执行。可用同等环境替换 `P`，需 Python 3.12、Torch 2.15.0+cu132、Triton 3.9、FlashInfer 0.7.7、sglang-kernel 0.4.12、Transformers 5.19。仓库固定 FlashInfer 0.7.8，启动还提示建议 CUDA 13.4，故不代表上游标准镜像。原版 `--help` 遇到 argparse 百分号格式错误，实际通过同版 `ServerArgs.add_cli_args` 获取 `launch-flags.txt`，每次成功运行都有对应 JSON 参数与 `/server_info` 快照。运行脚本只绑定本机 32961，单卡空闲才执行。源码快照不依赖当前工作树未提交内容，结果放独立临时目录。

```bash
set -eu
P="<venv>/bin/python"
export BENCH_CACHE="<benchmark-cache-dir>"
T=$(mktemp -d)
mkdir "$T/out" "$T/lp" "$T/moe" "$T/soft"
cp scripts/logprob/{measure,run,report,check_gpu}.py "$T/out/"
git -C sglang archive 215710f142 python | tar -x -C "$T"
for d in lp moe soft; do cp -a "$T/python" "$T/$d/"; done
for pair in lp:logprob moe:moe soft:softmax; do
  git -C "$T/${pair%:*}" apply --include='python/*' "$PWD/patches/${pair#*:}.patch"
done
for mode in A1 M1 L1 L2 A2; do
  src=$T
  case "$mode" in M1) src=$T/moe;; L*) src=$T/lp;; esac
  case "$mode" in L2|A2) export NO_TRACE=1;; *) unset NO_TRACE;; esac
  "$P" "$T/out/run.py" "q$mode" "$src" "$QWEN4"
  "$P" "$T/out/run.py" "o$mode" "$src" "$OCR"
done
"$P" "$T/out/run.py" qB1 "$T" "$QWEN4"
"$P" "$T/out/run.py" qC1 "$T/lp" "$QWEN4"
python "$T/out/report.py"
SITE=$(dirname "$(dirname "$P")")/lib/python3.12/site-packages/nvidia
LD_LIBRARY_PATH="$SITE/nvshmem/lib:$SITE/cudnn/lib:${LD_LIBRARY_PATH:-}" PYTHONPATH="$T/python" "$P" "$T/out/check_gpu.py" "$T"
printf 'Results: %s/out\n' "$T"
```

`q/o` 表示 Qwen4/OCR，`A` 是未修改基线，`M` 仅 MoE，`L` 仅打分，`B/C` 为独立打分基线/补丁。`results/logprob-runs.csv` 给出每次启动的范围、p95（10 批时等于最大值）及速率；`results/logprob-comparisons.csv` 为按 seed 对齐的输出及延迟差；`results/logprob-kernels.csv` 为轨迹摘要。`*.jsonl` 保留逐批 ID、分值摘要、耗时、轮号（负数为预热），`*-b1/` 和 `*-score16/` 保留 12 条独立 GPU trace。不要将原始日志或机器路径贴到公开 PR，使用英文稿和脱敏数据。回退时仅对无后续修改的独立工作树执行 `git -C sglang-h20 apply -R --check patches/logprob.patch`，确认后再去掉 `--check`。
