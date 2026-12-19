# 单卡恢复动作微调

这里使用本地 Fast-RUA-4B-SFT 权重做多模态 QLoRA。请先停掉 vLLM、SAM3 和仿真进程，单独使用一张 RTX 3090 或 4090。24 GB 是设计预算，能容纳的上下文长度和图片数以实测为准。

## 数据和环境

从仓库根目录执行。训练、推理分开安装，使用 Python 3.11。先按 [PyTorch 官方选择器](https://pytorch.org/get-started/locally/) 为驱动选择相互匹配的 CUDA 版 torch 和 torchvision，随后安装训练依赖。

```bash
python3.11 -m venv .venv-sft
source .venv-sft/bin/activate
# 在此执行官方提供的 torch、torchvision 安装命令
python -m pip install -r requirements-train.txt
python -m pip check
export CUDA_VISIBLE_DEVICES=0
MODEL=checkpoints/Fast-RUA-4B-SFT
DATA=datasets/recovery/train.jsonl
python -m recovery.train check --data "$DATA"
python -m recovery.train check --data "$DATA" --model "$MODEL" --max-length 12288
```

第一条检查仅用标准库验证结构和图片路径。第二条使用本地 processor 解码图片，检查聊天模板与监督边界，无须加载模型参数。默认上限为 12288 token，包含系统提示词和所有图片。检查输出中的 `longest` 是最长样本的 token 数，`over_limit`、`skipped_ids` 分别给出超限数和样本编号。超长样本整条跳过，全部超长会报错。若绝大多数超长，先检查图片数量及历史长度，再根据显存余量给 check 和 fit 同时传入 `--max-length 16384` 试验。

数据文件每行是一个决策，有唯一 `id`、`messages`、`tools` 与 `meta`。图片块形如 `{"type":"image","image":"images/example.jpg"}`，使用相对于 JSONL 所在目录的路径。工具调用参数为对象，末轮必须为 assistant 调用 python。训练仅接受 `meta.split=train`。按照原始轨迹分组后再划分数据，人工检查纠错动作与失败原因是否匹配，避免将偶然成功、重复无效调用和仿真真值当成监督信号。

## 先验证一步，再独立训练

```bash
python -m recovery.train fit --model "$MODEL" --data "$DATA" \
  --output runs/sft-smoke --max-steps 1 --accum 1
python -m recovery.train fit --model "$MODEL" --data "$DATA" \
  --output runs/adapter --epochs 1 --accum 4 --lr 1e-4 --seed 42
```

每次选择新的输出目录。`--max-steps` 是优化器步数上限，还受 `--epochs` 限制。首步只验证训练链路，不能据此报告性能提升。观察 `metrics.jsonl` 中的 token 平均损失和 PyTorch 分配峰值，另用 `nvidia-smi` 检查整卡使用量。遇到显存不足先对照检查结果调低 `--max-length`，同时记录被排除的样本数量和类型。梯度累积不会降低单条样本的前向显存。

默认微批量 1，NF4 双重量化，BF16 计算，梯度检查点，LoRA 秩 8、缩放参数 16。仅训练语言侧的注意力投影，冻结视觉编码器。关闭思考模板并移除最后一轮的自由文本。损失只覆盖末轮 Python 工具调用与结束 token，使用前一位置的预测，跨累积样本按目标 token 数归一。方法参考 [Fast-RUA 数据格式](https://github.com/roboterax/Fast-RUA/tree/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/sft)、[Qwen3.5 多模态前向接口](https://huggingface.co/docs/transformers/en/model_doc/qwen3_5) 和 [PEFT 量化训练](https://huggingface.co/docs/peft/en/developer_guides/quantization)。这是针对恢复动作的轻量微调。上游多节点 VQA 混合训练和在线 RL 不在本流程内。

## 导出和闭环验证

```bash
python -m recovery.train merge --model "$MODEL" --adapter runs/adapter --output runs/merged
```

重新加载同一份原始 BF16 权重，在 CPU 上合并适配器并保存 processor。为 4B 权重预留至少约 10 GB 可用磁盘和足够的主机内存。退出训练环境，使用服务脚本把模型路径换为 `runs/merged`，在同一组保留任务、种子、推理预算和触发策略上与未微调的 4B 模型比较。合并时原始权重未量化，输出与量化训练时的预测可能有差异。
