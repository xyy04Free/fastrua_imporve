# 用一张 24 GB 显卡启动 Fast-RUA 4B 和 LIBERO

这里的目标是 Linux x86_64 服务器上的 RTX 3090 或 4090。下面是待实机验证的起始配置。请先跑一个短回合，记录峰值显存、时间与错误，再扩大实验。关停推理服务后再做 SFT。

## 1. 检查主机

在不含空格的项目根目录运行。需要 Bash 4.4+、Git 2.25+、CPython 3.11 及 venv、curl、tar、gcc/g++ 和可用的 NVIDIA EGL。上游 `server` 固定使用 [CUDA 13.0 轮子](https://github.com/roboterax/Fast-RUA/blob/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd/scripts/install/versions.env)，要选驱动兼容 CUDA 13 的主机。容器需暴露 GPU 计算及图形能力。

```bash
nvidia-smi
python3.11 --version
ldconfig -p | grep -E 'libEGL(_nvidia)?\.so'
bash scripts/setup_gpu.sh
```

安装脚本固定 [Fast-RUA 源码](https://github.com/roboterax/Fast-RUA/tree/51f1db0f397e14f58b8ea71bb647a7cfe8ed28bd) 到 `.vendor/Fast-RUA` 并分别安装下列组件。中断后可以单独重跑失败的步骤。请勿与正在使用这些环境的任务并行安装。

| 分步命令 | 内容 |
| --- | --- |
| `bash scripts/setup_gpu.sh client` | `.venv` 内安装官方 harness 依赖、网关和 Hugging Face CLI |
| `bash scripts/setup_gpu.sh sim` | 上游 `harness/scripts/setup/setup_libero.sh`，创建独立的 `bench-libero` 环境并下载 LIBERO-PRO 仿真资产 |
| `bash scripts/setup_gpu.sh sam3` | `.venv-sam3` 内安装 CUDA 12.8 版 PyTorch 和 [Meta SAM3](https://github.com/facebookresearch/sam3/tree/8a0d491a3db545df8ef4a72893a01dbb5de8a33d) |
| `bash scripts/setup_gpu.sh server` | 用上游 `scripts/install.sh server` 在 `.vendor/serving` 下隔离安装 vLLM |

已有的非项目托管 `.venv` 和 `.venv-sam3` 会触发保护检查，请在干净目录部署。若管理员已提供兼容的 vLLM，可略过 `server`，启动时用 `PYTHON_BIN=/absolute/path/to/vllm-env/bin/python` 指定解释器。

## 2. 另行下载权重

先在 [SAM3 页面](https://huggingface.co/facebook/sam3) 确认条款并取得访问权限。请在自己的终端登录，勿把令牌放入仓库。Fast-RUA 采用上游的 [4B-SFT 检查点](https://github.com/roboterax/Fast-RUA#model-checkpoints)。

```bash
.venv/bin/hf auth login
.venv/bin/hf download Haodong082399/Fast-RUA-4B-SFT --revision 80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101 --local-dir checkpoints/Fast-RUA-4B-SFT
.venv/bin/hf download facebook/sam3 sam3.pt --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir checkpoints
```

如果权重已有本地副本，可在启动时设置 `MODEL_PATH` 指向完整 Hugging Face 模型目录，`SAM3_CHECKPOINT_PATH` 指向单个 `sam3.pt` 文件。

## 3. 启动和检查

终端 A 保持前台运行。默认选择设备 0，若调度器已设置单卡 `CUDA_VISIBLE_DEVICES` 则沿用它。请使用不含密钥和私有数据的独立仿真环境，模型生成的动作代码会在上游环境中执行。

```bash
bash scripts/serve_24g.sh
```

看到 `Ready` 后在终端 B 检查服务，然后按照项目首页运行实验。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18300/health
curl --noproxy '*' -fsS http://127.0.0.1:18080/v1/models
curl --noproxy '*' -fsS http://127.0.0.1:48710/health
```

客户端使用 `API_BASE=http://127.0.0.1:48710/v1`、`MODEL=fast-rua-4b`、`SAM3_URL=http://127.0.0.1:18300`。网关会覆盖请求中的模型名，切换策略前先检查网关返回的实际模型名。需要使用合并后的模型时，在终端 A 按 Ctrl+C 停止本次启动的三个进程，用 `nvidia-smi` 检查显存释放后再运行：

```bash
MODEL_PATH=runs/merged SERVED_NAME=fast-rua-4b-recovery bash scripts/serve_24g.sh
```

评测端也要使用相同模型名。只有 LoRA 适配器的目录无法作为 `MODEL_PATH`。每次启动的日志位于 `runs/servers/session.*/`，其中 `gateway_records` 含图像和完整请求，注意本地存储空间与隐私。

## 4. 单卡约束与排错

- vLLM 采用 BF16、单序列、单卡、eager 执行，关闭投机解码，不需要下载 27B 草稿模型。默认 `GPU_MEM_UTIL=0.65`，即 vLLM 按约 15.6 GiB 规划显存，SAM3 预热先于 vLLM。该比例不能保证整个系统的峰值。
- 上下文上限默认 24576，单次最多 8 张图，生成上限配置为 2048。客户端应控制图像历史和每轮生成预算，过长的文本历史仍可能超限。网关关闭思考模式，保留客户端的 `max_tokens`。默认用 `TEMPERATURE=0.0 TOP_P=1.0` 便于复查，正式评测需记录参数并对各组保持一致。
- 若 vLLM 启动报告可用显存不足，先排除其他进程，再尝试 `GPU_MEM_UTIL=0.58 MAX_MODEL_LEN=16384 bash scripts/serve_24g.sh`。如果提示 KV 缓存过小，优先缩短上下文。若模型权重本身或推理峰值仍超出预算，单独部署 SAM3 或换更大显存的卡。
- `sam3.log` 排查分割模型依赖及权重，`vllm.log` 排查 CUDA、模型及显存，`gateway.log` 和请求目录排查 HTTP 错误。三个健康检查成功仅代表服务已启动，还需确认仿真能正常渲染、工具有反馈并输出真实任务结果。
