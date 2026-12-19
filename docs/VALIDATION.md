# 验证记录

## 本地已检查

- Windows、Python 3.9 和 3.12 验证控制器、实验配置、重试、训练数据隔离和配对统计。缺失回合不会变成零分，已记录的任务失败不会在重试服务错误时被覆盖。
- 使用 Fast-RUA 提交 `51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd` 的 Episode、Gateway、工具协议、JPEG 处理和日志写入器跑两轮会话测试。模型 HTTP 返回、Python 动作执行和模拟器使用测试替身。检查第一次测量失败后，下一轮收到的提示、token 预算、图片和历史工具参数是否正确。
- 使用 [Fast-RUA-4B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT) 的公开 tokenizer、模板和图文处理器复核样本。最后一次工具调用和停止符参与损失，历史对话、图片占位符和尾随换行不计入目标。
- RTX 3050 Laptop 4 GB、PyTorch 2.7.1+cu118、Transformers 5.10.4、PEFT 0.20.0 和 bitsandbytes 0.49.2。在约 1635 万参数、随机初始化的缩小版 Qwen3.5 上，以合成图文输入完成一步 NF4 QLoRA，检查 LoRA B 权重变化、合并与重新加载。未加载 4B 权重。Transformers 对视觉 axial 位置编码给出校验提示，缺少融合算子时回退到 PyTorch，此测试通过。
- 两个 Linux 启动脚本通过 Bash 语法检查。尚未在 3090 或 4090 上执行安装、完整模型训练和真实 LIBERO 闭环。当前没有可报告的任务成功率或性能提升。

## 复查方法

```bash
bash -n scripts/setup_gpu.sh
bash -n scripts/serve_24g.sh
python -m unittest discover -s tests -v
# 已按 GPU 指南安装客户端时，可额外覆盖上游会话接口
PYTHONPATH=.vendor/Fast-RUA/harness/src .venv/bin/python -m unittest discover -s tests -v
```

在独立训练环境中，可选用下列命令检查缩小版模型。它会在临时目录中创建和清理随机权重，不修改已下载的模型。

```bash
PYTHONPATH=. .venv-sft/bin/python tests/smoke_qlora.py checkpoints/Fast-RUA-4B-SFT
```

若同一个测试环境同时装有 harness 的依赖和训练依赖，下面的命令会将两轮会话导出的图文样本交给官方 processor 做额外检查。仅需本地模型目录中的 tokenizer 文件、模板和配置。

```bash
FAST_RUA_PROCESSOR=checkpoints/Fast-RUA-4B-SFT PYTHONPATH=.vendor/Fast-RUA/harness/src \
  python -m unittest discover -s tests -p test_bridge.py -v
```

## 实验验收

1. 先跑 smoke 并核查每组的 `result.json`、相机图片、工具结果与服务日志。任一模式出现服务故障时先排错。仿真正常结束但未完成任务是有效失败。
2. 在 validation 上记录环境版本、GPU 型号、温度参数、推理峰值显存与耗时。查看告警前后帧，记录误报及漏报。若调整了预算或提示词，请换一个新目录。
3. 从 collect 检查导出数量和 `audit.json` 中各类拒绝原因，抽查空抓后是否确实重新定位。若只有少量候选，优先增加训练任务和故障类型。不要借用测试种子补充训练。
4. 冻结方案后，在相同任务和初始状态上评测自然失败及单次测量失效。分开报告两份 CSV、每组有效数量、配对胜负、端到端延迟和生成成本。每个运行目录保留计划和原始记录。
