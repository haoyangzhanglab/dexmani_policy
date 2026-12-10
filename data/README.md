# 示教数据与预训练权重

示教提供策略学习所需的观测与动作。部分配方还用外部权重或从示教预训练的产物初始化观测编码器与手姿表示。[策略配方](../README.md#策略配方)

## 任务示教

每个任务的示教保存在一个 Zarr 2 目录中。`data/` 保存按时间对齐的观测和动作，`meta/episode_ends` 标记回合边界，Zarr 属性记录任务、动作空间和控制周期。用顶层 `zarr_path` 选择示教，用 `action_key` 选择动作字段。训练按 `dataset.sensor_modalities` 读取观测。设为 `null` 的 `agent.action_dim` 或 `agent.state_dim` 从数据推断，显式指定的宽度须与数据一致。[策略配置](../dexmani_policy/configs)

| 数据来源 | 示教位置 | 默认动作表示与配置 |
| --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) | `robot_data/dexmani_sim/<task>.zarr` | 默认使用关节动作 `action`。 |
| [DexJoCo](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/<task>.zarr` | `+eval=dexjoco_env` 同时切换数据路径、机器人状态、动作和评测环境。`dp`、`dp3`、`flowmatch` 支持该配置，读取 `proprio` 和末端动作 `action_rotvec`。 |
| 真机 | 通过 `zarr_path` 指定 | 使用同一 Zarr 格式，观测和动作按所选配方读取。 |

Hand Query 读取形状为 `(5, 3)` 的 `finger_tactile_force`。DexManiSim 已对该字段做传感器归一化，策略使用 `identity` 保留输入值。

## 外部权重

外部权重保存在 `data/pretrained/`，策略通过配方的 `initialization` 引用权重。激活已安装依赖的 Python 环境后，在仓库根目录运行以下命令准备默认权重。[下载入口](../scripts/utils/download_pretrained.sh)

```bash
bash scripts/utils/download_pretrained.sh
```

默认下载 DINOv2-small，用于初始化 FlowMatch、SAT 和 DQ-RISE 的 RGB 编码器。DP 也可通过配方切换到 DINOv2。脚本接受 `dinov2`、`dinov3` 和 `siglip` 三个模型名。

DP 使用全局图像特征。FlowMatch、SAT 和 DQ-RISE 用相机内外参将点云 patch 中心投影到处理后的图像，在 ViT 特征网格上做双线性采样。处理后的图像高、宽均须是 ViT patch 尺寸的整数倍。相机后方或图像外的中心保留几何特征，RGB 特征置零。

## 从示教预训练

| 下游配方 | 预训练输入 | 产物与初始化配置 |
| --- | --- | --- |
| CordViP | 从手与物体点云、关节状态学习交互表征。启用接触损失时还需 `contact_map` 标签。[接触标签生成](../dexmani_policy/datasets/preprocess/contact_map.py) | `encoder.pt` → `initialization.encoder` |
| DQ-RISE | 从示教中的 XHand 关节目标学习离散手姿码本。 | `codebook.npz` → `initialization.codebook` |

CordViP 的默认配方使用离线接触标签。安装可选依赖 `python -m pip install -e '.[preprocess]'` 后，从原始示教生成带标签的预训练集。默认输出为原示教旁的 `cordvip/<原文件名>`，保留回合边界、手和物体的 XYZ 及关节状态。

```bash
python -m dexmani_policy.datasets.preprocess.contact_map \
  --zarr-path robot_data/dexmani_sim/pick_apple_messy.zarr
```

从仓库根目录运行对应的预训练模块。CordViP 的接触损失设为零时，可用 `zarr_path` 直接指定原始示教。下游策略训练使用含动作的原始示教。

```bash
python -m dexmani_policy.training.pretrain.obs.cordvip
python -m dexmani_policy.training.pretrain.hand_prior.vqvae
```

CordViP 预训练用 `--resume-from RUN_DIR` 续训，移动原有示教后可同时指定 `--zarr-path NEW_PATH`。训练结束后导出 `encoder.pt`。初始化策略时，编码器及其手点云、物体点云和关节状态的归一化参数一同加载。

可从任意已保存的 CordViP 预训练 checkpoint 单独导出编码器。

```bash
python -m dexmani_policy.training.pretrain.obs.cordvip \
  --export-encoder RUN_DIR/checkpoints/latest.pt encoder.pt
```

划分由数据中的同源回合分组以及 `dataset.seed`、`dataset.val_episodes` 和 `dataset.max_train_episodes` 确定。VQ-VAE 导出的码本保存手姿、手部归一化参数及训练和验证的来源回合 ID。DQ-RISE 拟合手臂的归一化参数，并直接使用码本中的手部参数。使用其他任务的码本或码本来源超出策略划分时，从头训练会记录警告。
