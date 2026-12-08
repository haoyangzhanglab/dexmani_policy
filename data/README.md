# 预训练权重

外部权重保存在 `data/pretrained/`，任务示教保存在 `robot_data/`。以下命令均在仓库根目录运行。

## 外部模型

按策略选择下载项。例如，训练 FlowMatch 时运行 `bash scripts/utils/download_pretrained.sh dinov2`。

| 策略或用途 | 下载项 | 下载的权重 |
| --- | --- | --- |
| FlowMatch、SAT、DQ-RISE | `dinov2` | [DINOv2-small](https://huggingface.co/facebook/dinov2-small) |
| R3D | `r3d` | [Uni3D](https://huggingface.co/eddie-cui/r3d-weights) 点云编码器 |
| DexLatent | `dexlatent` | [XHand 手部先验](https://github.com/EmptyBlueBox/DexLatent/blob/502750df34b9fa6a1b56a66481586887ec722f9c/Checkpoints/20260311_225425/checkpoint_epoch_1000.pt) 和 DINOv2-small |
| 可选 RGB 主干 | `dinov3` 或 `siglip` | [DINOv3-S](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) 或 [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) |

`all` 一次下载 DINOv2-small、Uni3D 和 DexLatent 手部先验。DP 默认从头训练 ResNet18。切换 RGB 主干时，同时设置 `agent.rgb_backbone_name` 和 `initialization.rgb`。 [DP 配置示例](../dexmani_policy/configs/dp.yaml)

SAT 从 DINOv2-small 初始化观测主干，动作 Backbone 随策略训练。新 SAT Checkpoint 包含重建模型所需的 RGB 架构和权重。

## 项目内预训练产物

**AFRO 和 CordViP** 用各自的预训练脚本从示教生成 `encoder.pt`。训练下游策略时，将 `initialization.encoder` 指向该文件。 [AFRO 脚本](../scripts/pretrain/afro.sh) · [CordViP 脚本](../scripts/pretrain/cordvip.sh)

**DQ-RISE** 先从 XHand 的 12 维关节目标训练手姿码本，再通过 `initialization.codebook` 加载 `codebook.npz`。默认配方使用最后一轮权重导出码本，轻量 XHand 配方按验证集关节角误差选择码本。 [默认配方](../dexmani_policy/configs/pretrain/hand_prior/vqvae.yaml) · [XHand 配方](../dexmani_policy/configs/pretrain/hand_prior/vqvae_xhand.yaml)

以下示例用 90 条示教训练 XHand 码本，留出 10 条做验证，再用全部 100 条训练策略。

```bash
task=multi_grasp
seed=42
vq_run="experiments/pretrain/vqvae/$task/$(date +%Y-%m-%d_%H-%M-%S)_seed${seed}"
bash scripts/pretrain/vqvae.sh --config=pretrain/hand_prior/vqvae_xhand task_name="$task" \
  dataset.max_train_episodes=90 dataset.val_episodes=10 vq_vae.seed="$seed" workspace.output_dir="$vq_run"
bash scripts/training/train.sh dqrise task_name="$task" dataset.max_train_episodes=100 \
  initialization.codebook="$vq_run/codebook.npz" training.loop.total_train_steps=50000
```

VQ-VAE 每个 code 的 EMA 计数从 1 开始，初始向量和等于初始 embedding。默认关闭 dead-code replacement。每轮的 `metrics.jsonl` 按 RVQ 层记录本轮至少命中一次的 code 数 `used_codes`、命中分布的 `perplexity`、零命中比例 `zero_hit_ratio = 1 - used_codes / codebook_size` 和最大 embedding 范数 `max_embedding_norm`。

每轮结束时，若任一层的 `embed`、`embedding_sum`、`cluster_size` 出现 NaN/Inf，或该层整轮没有 assignment，训练会报告层号并抛出 `FloatingPointError`。层指标、训练指标和验证指标也必须有限，检查通过后才写入本轮指标和 checkpoint。

导出码本的 `hand_prototypes` 按 PC1 排序。训练完成的 DQ-RISE 策略 checkpoint 已包含推理所需的码本。远端同步见 [SSH 部署指南](../SSH服务器训练部署.md)。

## 上游源码与资产条款

- AFRO、CordViP 和 R3D 的上游源码采用 MIT 许可。Uni3D 发布权重的单独许可待确认。 [AFRO](https://github.com/KolaKivy/AFRO/blob/283024a49e2c14bc030debf15383a4e7ee73836d/LICENSE) · [CordViP](https://github.com/xuanxuanzzzii/cordvip/blob/ad6d441abe7b0480cf79b0311db266965c1313b6/LICENSE) · [R3D](https://github.com/Wushr-Lance/R3D-Policy/blob/e637c0148376ddc4b5e667fa8f8e108cb8ff7a85/LICENSE)
- DQ-RISE 上游源码采用 CC BY-NC-SA 4.0。DexLatent 的本地实现保留上游 MIT 声明。 [DQ-RISE 许可](https://github.com/rise-policy/DQ-RISE/blob/2889d27fce823288e8dd12ec6e91506b52ed086a/LICENSE) · [DexLatent 声明](../dexmani_policy/agents/hand_prior/dexlatent.py)
- AdapTac 的包元数据标注 MIT，仓库许可证标注 CC BY-NC-SA 4.0，适用条款待确认。 [包元数据](https://github.com/kingchou007/adaptac-dex/blob/60e2ef1b7b0a29f5d29f5d755e8fe6d048f69fa5/pyproject.toml) · [仓库许可](https://github.com/kingchou007/adaptac-dex/blob/60e2ef1b7b0a29f5d29f5d755e8fe6d048f69fa5/LICENSE)
- DINOv3 权重适用随权重发布的 [DINOv3 许可条款](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/blob/3bf4720a82ec2066db88137180ff1f83a675cef0/LICENSE.md)。
