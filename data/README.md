# 预训练权重

`data/pretrained/` 存放外部视觉模型和手部先验，`robot_data/` 存放示教数据。

## 外部模型

在仓库根目录运行 `bash scripts/utils/download_pretrained.sh dinov2`，可将 DINOv2-small 权重下载到 `data/pretrained/dinov2-small/`。

| 模型与来源 | 下载项 | 用途 |
| --- | --- | --- |
| [DINOv2-small](https://huggingface.co/facebook/dinov2-small) | `dinov2`（也可用 `sat`、`dqrise`） | FlowMatch、SAT、DQ-RISE 和 DexLatent 的默认 RGB 主干 |
| [Uni3D](https://huggingface.co/eddie-cui/r3d-weights) | `r3d` | R3D 的点云编码器 |
| [DexLatent](https://github.com/EmptyBlueBox/DexLatent/blob/502750df34b9fa6a1b56a66481586887ec722f9c/Checkpoints/20260311_225425/checkpoint_epoch_1000.pt) | `dexlatent` | 冻结的 XHand 手部编码器与解码器，同时下载 DINOv2-small |
| [DINOv3-S](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `dinov3` | 可选 RGB 主干 |
| [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) | `siglip` | 可选 RGB 主干 |

`all` 下载默认配方使用的 DINOv2-small、Uni3D 和 DexLatent 手部先验。切换 RGB 主干时，在配方中同时指定 `agent.rgb_backbone_name` 和对应的 `initialization.rgb`。DP 默认从头训练 ResNet18，配方中附有 DINOv2 的完整示例。 [DP 配方](../dexmani_policy/configs/dp.yaml)

新训练使用 `agent.rgb_backbone_config.tune_mode=freeze` 或 `lora` 时，必须提供 `initialization.rgb`，否则会冻结随机初始化的主干，训练入口将报错。此约束同样适用于显式冻结的 ResNet。若要从零训练，使用 `tune_mode=full` 和 `initialization.rgb=null`；DINOv2、SigLIP 还需显式提供 `rgb_backbone_config.architecture`。通过 `initialization.policy` 热启动或恢复 checkpoint 时，RGB 权重来自 checkpoint，无需外部 RGB 权重来源。

## 上游源码与资产条款

| 组件 | 来源与核验状态 |
| --- | --- |
| AFRO 动力学预训练 | Qiwei Liang 的实现，MIT。 [上游 LICENSE](https://github.com/KolaKivy/AFRO/blob/283024a49e2c14bc030debf15383a4e7ee73836d/LICENSE) |
| CordViP 接触与协调 | Aureleo 的实现，MIT。 [上游 LICENSE](https://github.com/xuanxuanzzzii/cordvip/blob/ad6d441abe7b0480cf79b0311db266965c1313b6/LICENSE) |
| DQ-RISE VQ-VAE 与码本 | DQ-RISE 上游源码采用 CC BY-NC-SA 4.0。 [上游 LICENSE](https://github.com/rise-policy/DQ-RISE/blob/2889d27fce823288e8dd12ec6e91506b52ed086a/LICENSE) |
| DexLatent XHand 先验 | 本地改编保留 Yutong Liang 的 MIT 声明。 [本地声明](../dexmani_policy/agents/hand_prior/dexlatent.py) · [上游版本](https://github.com/EmptyBlueBox/DexLatent/tree/502750df34b9fa6a1b56a66481586887ec722f9c) |
| R3D / Uni3D | Shenrui Wu 的 R3D 上游源码采用 MIT。Uni3D 发布权重的单独许可待确认。 [上游 LICENSE](https://github.com/Wushr-Lance/R3D-Policy/blob/e637c0148376ddc4b5e667fa8f8e108cb8ff7a85/LICENSE) · [权重页](https://huggingface.co/eddie-cui/r3d-weights) |
| AdapTac 力引导 | 上游包元数据写 MIT，签入的 LICENSE 写 CC BY-NC-SA 4.0，适用条款待确认。 [包元数据](https://github.com/kingchou007/adaptac-dex/blob/60e2ef1b7b0a29f5d29f5d755e8fe6d048f69fa5/pyproject.toml) · [上游 LICENSE](https://github.com/kingchou007/adaptac-dex/blob/60e2ef1b7b0a29f5d29f5d755e8fe6d048f69fa5/LICENSE) |
| DINOv3 权重 | 适用发布资产随附的 DINOv3 条款。 [权重 LICENSE](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/blob/3bf4720a82ec2066db88137180ff1f83a675cef0/LICENSE.md) |

## 项目内预训练产物

- AFRO 和 CordViP 从示教训练 `encoder.pt`，将观测表征迁移到下游策略。
- DQ-RISE 从单帧 XHand 的 12 维关节目标学习两级残差码本，每级 4 项，共 16 个组合。策略联合预测 7 维手臂动作和 1 个连续手姿编号。 [DQ-RISE 论文 §III-B/C](https://arxiv.org/html/2509.17450v2)

默认的 `vqvae` 配方沿用 DQ-RISE 官方训练脚本的设置。编码器和解码器各 6 层、宽度 512、潜变量 256，均匀采样，batch 256，训练 1500 个 epoch。两层组合权重在训练中通过 softmax 学习，末轮导出按官方代码各取 0.5。本地默认配方将解码后的 XHand 手姿恢复为弧度做 PC1 排序，保存原型及其训练归一化参数，供策略在归一化空间标注。LAMP 的 DQ-style 基线同样等权导出，其训练参数 `1500` 指优化步数。 [DQ-RISE 训练命令](https://github.com/rise-policy/DQ-RISE/blob/2889d27fce823288e8dd12ec6e91506b52ed086a/scripts/command_train_vqvae.sh) · [官方导出代码](https://github.com/rise-policy/DQ-RISE/blob/2889d27fce823288e8dd12ec6e91506b52ed086a/eval_vqvae.py#L88-L114) · [LAMP 基线](https://github.com/dex-lamp/LAMP/blob/0467ba3504e0d199727a0586ba525c5fe14f8138/vq-vae/scripts/train_jax.py)

所有任务都可以显式选用 `vqvae_xhand`。它将编码器和解码器各缩到 3 层、宽度 128、潜变量 32，训练 600 个 epoch。两套配方都对训练帧均匀采样，使用 AdamW、学习率 `3e-4`、150 步 warmup、码字 EMA 衰减率 0.8，以及 3 倍逐关节加权 L1 加 5 倍 commitment MSE。 [默认配方](../dexmani_policy/configs/pretrain/hand_prior/vqvae.yaml) · [XHand 配方](../dexmani_policy/configs/pretrain/hand_prior/vqvae_xhand.yaml)

两套 VQ 配方按相同的规则划分原始示范。显式留出验证集时，验证示范取自打乱顺序中紧随训练集的部分。XHand 配方默认留出 10 条。下例取前 90 条训练 VQ 并拟合归一化参数，接下来的 10 条选择 VQ 权重，下游策略可使用全部 100 条。更换任务只需修改 `task`。

```bash
task=multi_grasp
vq_run="experiments/pretrain/vqvae/$task/xhand_seed42"
bash scripts/pretrain/vqvae.sh --config=pretrain/hand_prior/vqvae_xhand task_name="$task" \
  dataset.max_train_episodes=90 dataset.val_episodes=10 workspace.output_dir="$vq_run"
bash scripts/training/train.sh dqrise task_name="$task" dataset.max_train_episodes=100 dataset.seed=42 training.seed=42 \
  initialization.codebook="$vq_run/codebook.npz" training.loop.total_train_steps=50000
```

XHand 配方每 50 轮评估一次，共评估 12 个快照。每次评估用学得的 RVQ 层权重直接解码手姿，在 12 维物理关节角上做中心化 PCA，按 PC1 升序编号。每个验证帧在完整的 12 维弧度空间匹配最近原型。所有验证帧、所有手关节的平均绝对误差（`val_mae_rad`）最低的快照用于导出。

两套配方用 `vq_vae.codebook_export` 指定导出方式。默认值 `equal_weight_pc1_radians` 保存等权原型及其训练归一化参数，`xhand_learned_rvq_pc1` 保存学得权重直接解码的弧度原型及恒等归一化参数。两者都在物理关节角上做 PC1 稳定排序。

策略从 `codebook.npz` 读取有序的 `sorted_hand_poses` 和手部归一化参数。VQ 快照记录导出方式、权重和训练数据划分。XHand 的 `checkpoints/best_export.pt` 是全帧 MAE 最低的快照，验证指标保存在该快照的 `metrics` 及训练目录的 `metrics.jsonl`。默认配方使用 `checkpoints/last.pt`，显式留出验证集时也会记录重建误差和最近邻误差。单独导出在 CPU 上按快照记录的方式生成同一张表。

```bash
python -m dexmani_policy.training.pretrain.hand_prior.codebook \
  --checkpoint "$vq_run/checkpoints/best_export.pt" --output "$vq_run/reexport.npz"
```

新策略从第一步起使用 `initialization.codebook` 指定的固定码本。通过 `initialization.policy` 加载已有策略时，手型表和手部归一化参数一起从策略 checkpoint 恢复。

在远端使用这些权重时，按 SSH 指南同步所需文件。 [SSH 服务器训练部署](../SSH服务器训练部署.md)
