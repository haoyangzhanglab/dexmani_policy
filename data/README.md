# 示教数据与预训练权重

训练输入有两部分。每个任务的示教保存在 `robot_data/`，配方需要的外部模型保存在 `data/pretrained/`。AFRO、CordViP 和 DQ-RISE 还可以从示教中学习观测编码器或手姿码本。以下命令均在仓库根目录运行。

## 任务示教

| 数据来源 | 示教位置 | 配方选择 |
| --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) | `robot_data/dexmani_sim/<task>.zarr` | 默认环境，按所选策略导出对应观测，主配方默认读取关节动作 `action`。 |
| [DexJoCo 示教导出](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/<task>.zarr` | 使用 `+eval=dexjoco_env`，支持 `dp`、`dp3`、`flowmatch`，读取 `proprio` 和末端动作 `action_rotvec`。 |

每个任务使用一个 Zarr 2 目录。`data/` 下的观测和动作按时间对齐，`meta/episode_ends` 记录每个回合的结束位置。选择配方时先看其 `dataset.sensor_modalities`。例如 DP3 需要点云和机器人状态，FlowMatch 还需要 RGB 与相机内外参。点云每帧使用固定数量的有效点，XYZ 单位为米。Hand Query 使用基座坐标系下的场景点云、腕部位姿和指尖位置，各指的触觉力保留在传感器局部坐标系。[策略配置](../dexmani_policy/configs)

## 外部模型

DP 默认从头训练 ResNet18，DP3 也可直接使用示教训练。其余配方按需下载对应权重，例如 `bash scripts/utils/download_pretrained.sh dinov2`。

| 配方或用途 | 下载参数 | 用于初始化的模型 |
| --- | --- | --- |
| FlowMatch、SAT、DQ-RISE | `dinov2` | [DINOv2-small](https://huggingface.co/facebook/dinov2-small) 图像编码器 |
| R3D | `r3d` | [Uni3D](https://huggingface.co/eddie-cui/r3d-weights) 点云编码器 |
| DexLatent | `dexlatent` | DINOv2-small 和 [XHand 连续手姿先验](https://github.com/EmptyBlueBox/DexLatent/blob/502750df34b9fa6a1b56a66481586887ec722f9c/Checkpoints/20260311_225425/checkpoint_epoch_1000.pt) |
| 可选 RGB 主干 | `dinov3` 或 `siglip` | [DINOv3-S](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) 或 [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) |

下载参数 `all` 会准备 DINOv2-small、Uni3D 和 DexLatent 手姿先验。切换 RGB 主干时，将 `agent.rgb_backbone_name` 和 `initialization.rgb` 一起改为所选架构和权重路径。[DP 配置示例](../dexmani_policy/configs/dp.yaml)

## 从示教预训练

| 下游策略 | 预训练输入与入口 | 训练主策略时使用 |
| --- | --- | --- |
| AFRO | 在原始示教上运行 [afro.sh](../scripts/pretrain/afro.sh)，学习场景动力学表征 | `initialization.encoder=<预训练目录>/encoder.pt` |
| CordViP | 用含手与物体点云及接触标签的示教运行 [cordvip.sh](../scripts/pretrain/cordvip.sh) | `initialization.encoder=<预训练目录>/encoder.pt` |
| DQ-RISE | 从示教中的 12 维 XHand 关节目标训练 [VQ-VAE](../scripts/pretrain/vqvae.sh)，得到离散手姿码本 | `initialization.codebook=<预训练目录>/codebook.npz`，另需 DINOv2-small |

**CordViP** 默认从 `robot_data/dexmani_sim/cordvip/<task>.zarr` 读取预训练数据。若只有原始示教，先在 `policy` 环境安装 Open3D，再生成接触标签并预训练编码器。下游策略训练读取原始任务示教。

```bash
python -m dexmani_policy.datasets.preprocess.contact_map \
  --zarr-path robot_data/dexmani_sim/multi_grasp.zarr
bash scripts/pretrain/cordvip.sh task_name=multi_grasp
```

**DQ-RISE** 的默认 VQ-VAE 配方从最后一轮权重导出码本，XHand 配方按验证集关节角误差选择码本。下面以 100 条示教为例，用 90 条训练 XHand 码本、10 条选码本，再用全部 100 条训练策略。训练后的策略 checkpoint 已包含推理所需的码本。[默认配方](../dexmani_policy/configs/pretrain/hand_prior/vqvae.yaml) · [XHand 配方](../dexmani_policy/configs/pretrain/hand_prior/vqvae_xhand.yaml)

```bash
TASK=multi_grasp
VQ_RUN="experiments/pretrain/vqvae/$TASK/$(date +%Y-%m-%d_%H-%M-%S)_seed42"
bash scripts/utils/download_pretrained.sh dinov2
bash scripts/pretrain/vqvae.sh --config=pretrain/hand_prior/vqvae_xhand task_name="$TASK" \
  dataset.max_train_episodes=90 dataset.val_episodes=10 vq_vae.seed=42 workspace.output_dir="$VQ_RUN"
bash scripts/training/train.sh dqrise task_name="$TASK" dataset.max_train_episodes=100 \
  initialization.codebook="$VQ_RUN/codebook.npz" training.loop.total_train_steps=50000
```

## 上游来源与许可

- AFRO、CordViP 和 R3D 的上游源码采用 MIT 许可。Uni3D 发布权重的单独许可待确认。[AFRO](https://github.com/KolaKivy/AFRO/blob/283024a49e2c14bc030debf15383a4e7ee73836d/LICENSE) · [CordViP](https://github.com/xuanxuanzzzii/cordvip/blob/ad6d441abe7b0480cf79b0311db266965c1313b6/LICENSE) · [R3D](https://github.com/Wushr-Lance/R3D-Policy/blob/e637c0148376ddc4b5e667fa8f8e108cb8ff7a85/LICENSE)
- DQ-RISE 上游源码采用 CC BY-NC-SA 4.0。DexLatent 的本地实现保留上游 MIT 声明。[DQ-RISE 许可](https://github.com/rise-policy/DQ-RISE/blob/2889d27fce823288e8dd12ec6e91506b52ed086a/LICENSE) · [DexLatent 声明](../dexmani_policy/agents/hand_prior/dexlatent.py)
- AdapTac 的包元数据标注 MIT，仓库许可证标注 CC BY-NC-SA 4.0，适用条款待确认。[包元数据](https://github.com/kingchou007/adaptac-dex/blob/60e2ef1b7b0a29f5d29f5d755e8fe6d048f69fa5/pyproject.toml) · [仓库许可](https://github.com/kingchou007/adaptac-dex/blob/60e2ef1b7b0a29f5d29f5d755e8fe6d048f69fa5/LICENSE)
- DINOv3 权重适用随模型发布的许可条款。[DINOv3 权重许可](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/blob/3bf4720a82ec206db88137180ff1f83a675cef0/LICENSE.md)
