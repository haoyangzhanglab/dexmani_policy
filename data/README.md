# 示教数据与视觉权重

根据[策略配方](../README.md#策略配方)选择环境，准备 `robot_data/` 下的任务示教。使用 ViT 时还要准备 `data/pretrained/` 下的[视觉权重](#视觉权重)。以下命令在仓库根目录执行。

## 示教与动作空间

一个任务对应一个 Zarr v2 目录。下表以两个单臂任务为例，列出每帧的本体状态和默认动作目标。

| 环境与机器人 | 示例路径 | 本体状态 | 动作目标 |
| --- | --- | --- | --- |
| DexManiSim · xArm7 + XHand | `robot_data/dexmani_sim/pour.zarr` | `joint_state`，19 个关节角 | `action`，7 个手臂和 12 个手指关节目标 |
| DexJoCo · Panda + Allegro | `robot_data/dexjoco/water_plant.zarr` | `proprio`，位置、四元数（wxyz）和 16 个手指关节角，共 23 维 | `action_rotvec`，位置、旋转向量和 16 个手指关节目标，共 22 维 |

在 [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) 中用 `dexmani_sim/data_process/hdf5_to_zarr.py` 将 HDF5 示教导出到 `mimic_data/dataset/`，再把任务的 `.zarr` 目录复制到 `robot_data/dexmani_sim/`。DP、DP3 和 ManiFlow 也可用 `action_key=action_ee` 选择 21 维动作，由末端位置、6D 旋转和 12 个手指关节目标组成。

按 [DexJoCo 导出说明](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教)生成示教并放在 `robot_data/dexjoco/`。`action_rotvec` 的末端目标在世界坐标系下，点云在机器人基座坐标系下。`action` 保留四元数形式的专家动作，供轨迹回放。

### 回合与时间对齐

[环境配置](../dexmani_policy/config/env)根据 `task_name` 选择路径，数据放在其他位置时可在[训练命令](../README.md#训练)中覆盖 `zarr_path`。

- `data/<字段名>` 沿时间拼接所有回合。第 `t` 行观测采集于执行第 `t` 行动作之前。
- `meta/episode_ends` 记录每个回合结束时的累计帧数。例如 `[100, 180]` 表示两个回合分别占用 `[0, 100)` 和 `[100, 180)`。
- 根属性 `task_name` 与训练任务一致，`dt` 是以秒为单位的控制周期。DexManiSim 导出 `action_space=joint`。DexJoCo 导出 `action_space=eef_rotvec` 和 `observation_timing=before_action`，评测还会用到 `data_processing` 中的观测处理参数。

## 各配方的观测

主策略在动作目标之外还读取下表中的观测。表中本体状态随环境取 `joint_state` 或 `proprio`。

| 配方 | Zarr 中的观测字段 |
| --- | --- |
| `hand_query`、`sar_hq` | `point_cloud`、`eef_pose`、`fingertip_xyz`、`finger_tactile_force`。设 `policy.encoder.use_tactile=false` 可省略触觉力 |
| `dp` | `rgb`、本体状态 |
| `dp3`、`maniflow` | `point_cloud`、本体状态。DP3 默认取 XYZ，ManiFlow 取 XYZRGB |
| `cordvip` | `hand_pointcloud`、`object_pointcloud`、`joint_state` |
| `flowmatch`、`sat`、`hantoken`、`dqrise`、`cola_flow`、`ldp_flow` | `rgb`、`point_cloud`、`camera_intrinsic`、`camera_extrinsic`、本体状态 |

两个示例的 `point_cloud` 每帧均为 `[1024, 6]`，前三列是 XYZ，后三列是取值在 `[0, 1]` 的 RGB。

- **手部查询**要求点云、腕部位姿 `eef_pose`（位置和 6D 旋转）和指尖位置共用机器人基座坐标系。`fingertip_xyz` 和 `finger_tactile_force` 均为 `[5, 3]`，手指顺序须一致。
- **[RGB 与点云融合](../dexmani_policy/models/obs/fusion/rgb_point.py)** 需要将点云投影到图像。`rgb` 为 `uint8 [H, W, 3]`。内参对应原始图像，外参从点云坐标系变换到 OpenCV 相机坐标系，两者分别为按行展开的 3×3 和 3×4 矩阵。

[预训练](../README.md#两阶段训练)只读取目标所需的字段。VQ-VAE 取单帧动作中的手指关节目标。时序 VAE 取 `action_rotvec` 序列，条件时序 VAE 还取 `point_cloud` 和 `proprio`。CordViP 编码器使用两组点云、关节状态和[接触标签](#cordvip-接触标签)，无需动作。

## 从轨迹到训练样本

1. [按示教划分数据集](../dexmani_policy/datasets/episodes.py)。`dataset.seed` 固定原始示教的随机顺序，`dataset.max_train_episodes` 限制训练示教数，`dataset.val_episodes` 指定留出数。同一条真机示教的多个片段按 `source_episodes` 一起划分。
2. [在回合内采样窗口](../dexmani_policy/datasets/windows.py)。观测截至当前时刻，动作标签覆盖整个窗口。越过边界时重复首帧或末帧。
3. [通用示教数据集](../dexmani_policy/datasets/demonstrations.py)只用训练集原始帧拟合新的归一化参数，避免重叠窗口和边界补帧改变权重。[在线增强](../dexmani_policy/datasets/augmentation.py)按配方对采样后的窗口做随机变换。

可在训练前直接读取一个样本，检查字段和时间维度。

```python
from dexmani_policy.train import build_dataset, load_config

cfg = load_config("hand_query", ["task_name=pour", "dataset.max_train_episodes=1"])
sample = build_dataset(cfg)[0]
print({key: tuple(value.shape) for key, value in sample["obs"].items()})
print(tuple(sample["action"].shape))
```

这个样本包含 `[2, 1024, 3]` 的点云和 `[16, 19]` 的动作标签。推理时跳过历史动作，具体对齐方式见[时间窗口示例](../README.md#整体架构)。

## 视觉权重

DP 默认从头训练 ResNet-18，无需下载权重，也可切换到下表中的 ViT。RGB 与点云融合依赖 ViT 的局部图像特征，默认使用冻结的 DINOv2-Small。

| 视觉骨干 | 下载命令 | [训练参数](../dexmani_policy/config/common/vision.yaml) |
| --- | --- | --- |
| [DINOv2-Small](https://huggingface.co/facebook/dinov2-small) | `./scripts/download_pretrained.sh dinov2` | `vision=dinov2` |
| [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `./scripts/download_pretrained.sh dinov3` | `vision=dinov3` |
| [SigLIP B/16](https://huggingface.co/google/siglip-base-patch16-224) | `./scripts/download_pretrained.sh siglip` | `vision=siglip` |

[下载脚本](../scripts/download_pretrained.sh)和训练共用 `initialization.rgb` 指定的目录。已有本地权重时，可将它指向包含匹配的 `config.json` 和 `model.safetensors` 的目录。

## CordViP 接触标签

使用默认的 `pretrain/cordvip` 配方前，先从原始示教生成接触标签。已有带标签的数据时可跳过此步。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

[离线标注](../dexmani_policy/datasets/preprocess/contact_map.py)根据物体表面法向和手部点云计算每个物体点的接触分数，`contact_map` 与物体点序一一对应。

- [编码器预训练](../dexmani_policy/datasets/variant/cordvip.py)读取生成的 `robot_data/dexmani_sim/cordvip/pour.zarr`，其中包含两组点云、关节状态和接触标签。
- 主策略 `cordvip` 仍读取原始 `robot_data/dexmani_sim/pour.zarr`，训练和推理都无需接触标签。
