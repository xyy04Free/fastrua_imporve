# Fast-RUA 单卡仿真与失败恢复

在 LIBERO 桌面操作任务中，机械臂第一次没抓到碗时，模型能否利用夹爪反馈重新观测并完成放置？每轮都提示模型复核，又会额外消耗多少时间和生成 token？

本项目基于 [Fast-RUA-4B-SFT](https://github.com/roboterax/Fast-RUA#model-checkpoints) 和上游的 [LIBERO 仿真接口](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/examples/eval/eval_libero.sh)，实现按需复核、多模态纠错样本导出和 4 位 QLoRA 微调。研究思路来自 [Fast-RUA 第五节](https://arxiv.org/html/2612.06021v3#S5)。仅在仿真中执行模型动作代码。

**运行条件**　目标机器为 Linux x86_64 和单张 RTX 3090 / 4090 24 GB。模型服务、SAM3 和仿真运行时共用一张卡。训练前关停推理服务。项目固定上游提交，不会修改上游源代码。24 GB 容量和任务表现尚待实机验证，测试范围见[验证记录](docs/VALIDATION.md)。

## 1. 在本机检查代码

在项目根目录运行。规划、统计和单元测试只需要 Python 3.9 及以上版本，未安装上游时跳过一项集成测试。

```bash
python -m unittest discover -s tests -v
python -m recovery.run smoke runs/smoke --plan-only
python -m recovery.report runs/smoke --csv runs/smoke/audit.csv
```

此时三组任务都应显示 missing，成功率为 n/a。命令只生成计划和审计表，不生成模拟成绩。

## 2. 在单卡服务器运行

按 [GPU 部署指南](docs/GPU.md) 准备 Linux、驱动和 EGL。安装脚本分别创建仿真、客户端、SAM3 和 vLLM 环境。先取得 [SAM3 权重访问权限](https://huggingface.co/facebook/sam3)。在独立的仿真环境执行，避免挂载个人数据和凭据。

```bash
# 终端 A · 首次部署
bash scripts/setup_gpu.sh
.venv/bin/hf auth login
.venv/bin/hf download Haodong082399/Fast-RUA-4B-SFT --revision 80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101 --local-dir checkpoints/Fast-RUA-4B-SFT
.venv/bin/hf download facebook/sam3 sam3.pt --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir checkpoints
bash scripts/serve_24g.sh
```

看到 Ready 后在项目根目录另开终端 B。第一次运行只比较一个任务和一个初始状态。

```bash
source .venv/bin/activate
python -m recovery.run smoke runs/smoke
python -m recovery.report runs/smoke --csv runs/smoke/audit.csv
```

检查 `runs/smoke/<模式>/libero_spatial_t0/0/summary.json`、原始记录中的 `events.jsonl`、`cells.jsonl` 和 `frames/`。先确认真实画面、动作反馈、回合结束原因和显存占用，再扩大实验。若某组 valid=false，解决服务问题后加 `--retry-invalid` 重试。已有有效失败会保留，旧的异常记录另存为 `invalid_N.json`。

## 3. 比较策略

| 模式 | 模型 | 下一轮如何决策 |
|---|---|---|
| baseline | 4B-SFT | 保留上游反馈，不加提示，生成上限 768 |
| fixed | 4B-SFT | 每轮附加复核提示，生成上限 1536 |
| adaptive | 4B-SFT | 仅在有告警的下一轮加入针对性提示，将上限从 768 提到 1536 |
| adaptive_sft | 合并后的 4B | 沿用 adaptive 的控制器，单独衡量微调的增益 |

控制器只读取工具返回的可见信息。空抓、滑落、运动受阻、无法到达、目标未找到、调用错误、输出截断和连续无进展的相同调用均可触发告警。张开夹爪和可达性试探不会单独触发空抓或运动告警。生成上限是预算，网关始终关闭思考模板。此处的自适应推理指改变下一轮指令和生成预算。baseline 使用本项目的短上下文与生成配置，不能与论文中 27B-RL 的成绩直接对照。

示例见 [policy.py](recovery/policy.py) 和 [bridge.py](recovery/bridge.py)。每轮的告警、实际延迟、工具调用和后续异常会写入回合记录。判定成功仅使用仿真器返回的最终结果。

## 4. 采集数据与微调

```bash
# 终端 B · 仍使用原始 4B 服务
python -m recovery.run validation runs/validation
python -m recovery.report runs/validation --csv runs/validation/audit.csv
python -m recovery.run collect runs/collect
python -m recovery.export runs/collect datasets/recovery
python -m recovery.train check --data datasets/recovery/train.jsonl
```

- [采集配置](configs/collect.json) 使用 3 个任务，每个任务 12 个初始状态。每集第一次调用 `robot.measure` 时模拟一次 NotFound，未调用时保留 `injected=false`。这是可控的传感工具故障，不能当作自然失败。将配置另存并把 `fault` 改为 `none`，即可独立采集自然恢复样本。
- 仅导出成功回合中受告警触发、执行了有效工具且未立即产生新告警的候选轮次。保留当时可见的历史、图像与工具签名，图像按内容去重。回合成功不意味着每次纠错都正确，请结合原始代码和图片抽查。若无可用训练样本，导出会明确失败并保留审计记录。
- 按[上游种子划分](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/harness/src/rua_harness/benches/libero/protocol.py)使用 0–9 训练、10–19 验证、20–29 测试。导出命令拒绝包含测试种子的计划。完整检查见 `datasets/recovery/audit.json`。
- 终端 A 按 Ctrl+C 释放显存。按 [SFT 指南](docs/SFT.md) 执行图文预检、一步试训、正式训练和 CPU 合并。目标目录为 `runs/merged`。训练只监督最后一轮纠错工具调用及结束符，冻结视觉编码器。

## 5. 按初始状态配对评测

冻结训练方案后再跑测试。用原始 4B 服务在终端 B 运行前三组。自然任务和注入一次感知故障的任务分开统计。

```bash
python -m recovery.run test runs/test
python -m recovery.run fault_test runs/fault_test
```

终端 A 停止原服务，载入合并后的模型。单卡同时只加载一个策略。

```bash
MODEL_PATH=runs/merged SERVED_NAME=fast-rua-4b-recovery bash scripts/serve_24g.sh
```

在终端 B 补齐第四组。

```bash
python -m recovery.run test runs/test --stage merged
python -m recovery.run fault_test runs/fault_test --stage merged
python -m recovery.report runs/test --csv runs/test/audit.csv
python -m recovery.report runs/fault_test --csv runs/fault_test/audit.csv
```

两个测试计划分别为 3 个任务 × 10 个种子 × 4 种模式，共 240 回合。可先用 validation 的 27 回合估计成本。不要把它们当作 LIBERO 全集成绩。原始权重可能已见过这些任务，本项目仅保留未参与本次微调的初始状态。

| 指标 | 统计口径 |
|---|---|
| paired / sr_pct | 所有模式都有效的相同任务、种子数量及该集合上的任务成功率 |
| alarmed / alarm_sr_pct | 收到过告警的回合数及其中最终成功比例 |
| injected / injected_sr_pct | 实际触发一次故障的回合数及其中最终成功比例 |
| win / loss / tie | 与首组相比，成功状态由败转胜、由胜转败或不变的数量 |
| tokens / seconds / calls | 每回合平均生成 token、总耗时和模型工具调用数 |
| p95_s | 共同有效回合内所有模型决策耗时的第 95 百分位 |

注入和告警子集会随策略改变，条件成功率只能作辅助诊断。主结论应同时报告完整配对成功率、各组缺失和异常数、时间及 token 开销。完整四组计划在合并模型尚未运行时会显示零对有效样本。若只研究未微调的三组，使用 validation 或另建仅含三组的配置及输出目录。

## 代码与许可证

本仓库沿用 [MIT License](LICENSE)。上游 [Fast-RUA](https://github.com/roboterax/Fast-RUA/tree/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd) 依赖、模型、SAM3 和仿真资产分别适用各自条款。请勿提交权重、令牌、完整会话图片和本地运行目录。
