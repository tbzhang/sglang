# H20 单卡 SGLang 优化：思路与实测结果

本分支汇总单卡 NVIDIA H20 上围绕 Qwen4-35B-A3B-FP8、Qwen3.6/3.5-35B-A3B（BF16）与 DeepSeek-OCR（BF16 文本侧）做过的 SGLang 优化探索，包含**设计思路、英文 PR 稿、中文实测报告、独立补丁与脱敏汇总数据**。所有实验基线为上游 `215710f142`，TP1；环境为 PyTorch 2.15.0+cu132、Triton 3.9.0、FlashInfer 0.7.7（与仓库 pin 0.7.8 不同）、Transformers 5.19.0、sglang-kernel 0.4.12。

这里只保存文档、补丁和汇总 CSV，不含原始服务日志、GPU trace 或任何本机路径；不改动已提交 PR 的 `perf/qwen4-h20-hc-decode` 分支。所有结论均为特定负载、特定单机上的代码级 A/B 结果，不是通用加速比或生产 SLA 保证。

## 总览

| 优化项 | 核心思路 | 状态 | 关键结果 | 详情 |
|---|---|---|---|---|
| 混合 Prompt Top-K 裁边 | 按 CPU 侧 chunk 跨度只裁首尾 `top_k=0` 行，logits 与归一化量同步切片，仍只调用一次 `topk` | 推荐优先 Draft PR | `[0,16,0]` 中位延迟 Qwen4 FP8 −5.05%、OCR −10.54%；`mbtopk` GPU 时间 8.865→1.287 ms / 4.712→0.767 ms；120 批打分输出完全一致；无裁边对照回退 1.2–1.4% | [PR-logprob.md](PR-logprob.md)、[report-logprob.zh.md](report-logprob.zh.md) |
| H20 MoE 上投影配置 | 仅新增 Triton 3.9.0 下 `E=256,N=512` 的 H20 配置表，M=4/8 档改 BK、stages 并启用 weight TMA，保留全部 18 档锚点 | 推荐 Draft PR（配置单文件） | 多主题 8 条短文本：Qwen3.6/3.5 P50 −5.72% / −5.53%，上投影 decode GPU 150.263→127.562 / 156.147→130.227 ms；640/640 输出一致；固定随机 ID 仅 −1.39% / −0.47%，FP8 不命中 | [PR-moe-up.md](PR-moe-up.md)、[report-moe-up.zh.md](report-moe-up.zh.md) |
| QSA 长 prefill 分块配置 | 仅对 H20、BF16、16/2 头、head_dim=256、`total_q∈[2048,8192]`、非 batch-invariant 的长 Qwen4 prefill 选 `block_n=64, warps=4, stages=2` | 候选代码 + 正确性单测，未做端到端测速 | 新增参考实现对拍单测；尚无速度数据，不能直接投稿 | [report-other-experiments.zh.md](report-other-experiments.zh.md)、[patches/qsa-long-prefill.patch](patches/qsa-long-prefill.patch) |
| MoE 归约小批特化（M1） | BF16 + PDL + M≤32、K∈{6,8,10}、H∈[1024,4096] 时改为 512 列/4 warps 并按固定 K 展开 | 不单独投稿 | B1 改善 <1%；70/70 GPU 精确相等，5 个单测通过；Qwen4 贪心长序列基线自身不稳定 | [patches/moe-sum-reduce.patch](patches/moe-sum-reduce.patch) |
| 确定性 Softmax 原地写 | 连续 CUDA logits 的 `softmax + copy` 改为 `softmax(out=logits)` | 未完成模型 A/B | 9 组 GPU 运算相等、6 项采样单测通过；确定性服务基线被 FlashInfer/GDN 非连续布局问题阻塞，未测候选服务 | [patches/softmax.patch](patches/softmax.patch) |
| FlashInfer Radix Top-K 替换评估 | 比较 Radix 与 PyTorch top-k 的分值和 ID 顺序 | 不采用 | 256×248320、前 32 列同分、K=16 时分值相等但返回 ID 顺序不同，不换语义换速度 | [results/radix.json](results/radix.json) |
| `moe_sum_add_shared` 单测 | 为融合归约 + 共享残差补充舍入边界和 CUDA Graph 重放测试 | 独立测试补丁 | 覆盖 tie 舍入顺序、残差不被修改、图重放更新输入 | [patches/moe-sum-add-shared-test.patch](patches/moe-sum-add-shared-test.patch) |

## 目录结构

- `PR-logprob.md`、`PR-moe-up.md`：可直接作为 Draft PR 正文的英文稿（含动机、改动、正确性、测速与 checklist）。
- `report-logprob.zh.md`、`report-moe-up.zh.md`：中文实测报告，含完整实验矩阵、对照、边界与复现说明。
- `report-other-experiments.zh.md`：其余候选/负结果实验的整理。
- `patches/`：针对 `215710f142` 的独立补丁，彼此不叠加。
- `results/`：脱敏后的配对输出、逐次运行和 kernel/trace 汇总表。
- `scripts/`：脱敏后的复现脚本与测量/汇总代码；路径均由环境变量给出。

## 共同边界

- 所有测速都是非流式本机 `/generate` 批延迟（HTTP 边界，不含客户端 JSON 解码、服务冷启动、JIT 与采集），不是 TTFT/TPOT、固定到达率或 SLA goodput。
- 输出一致性是固定输入下的路径/数值对照，不是模型质量评测；随机 token 回放不代表语义质量。
- `k=0` 指只要观察 token 的分值而非完全不打分的对话请求；MoE 配置表中 CUDA Graph 的 `M` 是捕获档位而非实时并发数。
- 未覆盖 TP>1、LoRA、多卡、其他 GPU、多模态、官方精度套件和上游完整 CI。投稿前需按两份 PR 稿中的 checklist 在固定依赖、独占资源上复验。
