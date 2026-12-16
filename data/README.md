# 示教数据与视觉权重

先按[策略配方](../README.md#策略配方)选择环境和观测，再准备所需数据。`robot_data/` 存放任务示教，`data/pretrained/` 存放[视觉权重](#视觉权重)。仅在使用接触监督预训练 CordViP 时需要[接触标签](#cordvip-接触标签)。下文路径和命令均以仓库根目录为准。

## 示教与动作空间

一个任务对应一个 Zarr v2 目录。[环境配置](../dexmani_policy/config/env)根据 `task_name` 选择路径。数据位于其他位置时，可在[训练命令](../README.md#训练)中指定 `zarr_path=/path/to/task.zarr`。

| 单臂任务示例 | DexManiSim · xArm7 + XHand | DexJoCo · Panda + Allegro |
| --- | --- | --- |
| 示教路径 | `robot_data/dexmani_sim/pour.zarr` | `robot_data/dexjoco/water_plant.zarr` |
| 本体状态 | `joint_state`，7 个手臂关节角和 12 个手指关节角 | `proprio`，末端位置、四元数（wxyz）和 16 个手指关节角，共 23 维 |
| 默认动作 | `action`，19 个关节目标 | `action_rotvec`，末端位置、旋转向量和 16 个手指关节目标，共 22 维 |

**[DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim)** 用 `dexmani_sim/data_process/hdf5_to_zarr.py` 转换 HDF5 示教，将 `mimic_data/dataset/` 中的 `.zarr` 目录复制到 `robot_data/dexmani_sim/`。DP、DP3 和 ManiFlow 还支持 `action_key=action_ee`，由末端位置、6D 旋转和 12 个手指关节目标组成，共 21 维。

**DexJoCo** 按[导出说明](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教)生成 `rand_obj` 示教，放入 `robot_data/dexjoco/`。末端目标在世界坐标系下，点云在机器人基座坐标系下。原始 `action` 保留四元数，训练读取 `action_rotvec`。

## 各配方的观测

除动作标签外，主策略还读取下表中的观测。本体状态随环境取 `joint_state` 或 `proprio`。

| 配方 | Zarr 观测字段 |
| --- | --- |
| `hand_query`、`sar_hq` | `point_cloud`、`eef_pose`、`fingertip_xyz`、`finger_tactile_force`。设 `policy.encoder.use_tactile=false` 可省略触觉 |
| `dp` | `rgb`、本体状态 |
| `dp3`、`maniflow` | `point_cloud`、本体状态。DP3 默认取 XYZ，ManiFlow 取 XYZRGB |
| `cordvip` | `hand_pointcloud`、`object_pointcloud`、`joint_state` |
| `flowmatch`、`sat`、`hantoken`、`dqrise`、`cola_flow`、`ldp_flow` | `rgb`、`point_cloud`、`camera_intrinsic`、`camera_extrinsic`、本体状态 |

两份示例数据的 `point_cloud` 每帧均为 `[1024, 6]`，前三列是 XYZ，后三列是取值在 `[0, 1]` 的 RGB。

- **[手部查询](../dexmani_policy/models/obs/fusion/hand_query.py)** 要求点云、腕部位姿 `eef_pose`（位置和 6D 旋转）与指尖位置共用基座坐标系。`fingertip_xyz` 和 `finger_tactile_force` 均为 `[5, 3]`，手指顺序须一致。
- **[RGB 与点云融合](../dexmani_policy/models/obs/fusion/rgb_point.py)** 将点云投影到 `uint8 [H, W, 3]` 的图像。内参对应原图，外参将点云坐标变换到 OpenCV 相机坐标系。两者分别为按行展开的 3×3 和 3×4 矩阵。

[预训练](../README.md#两阶段训练)按目标读取字段。VQ-VAE 取单帧动作中的手指关节目标。时序 VAE 取 `action_rotvec` 序列，条件时序 VAE 还取 `point_cloud` 和 `proprio`。CordViP 预训练使用[接触标签](#cordvip-接触标签)，无需动作。

## 从轨迹到训练样本

**第 `t` 行观测在执行第 `t` 行动作前采集。** `data/<字段名>` 沿时间拼接各回合。`meta/episode_ends` 记录累计帧数，例如 `[100, 180]` 对应两个回合 `[0, 100)` 和 `[100, 180)`。

根属性记录 `task_name`、控制周期 `dt`（秒）和 `action_space`。DexManiSim 导出 `joint`，DexJoCo 导出 `eef_rotvec` 和 `observation_timing=before_action`。DexJoCo 评测还会读取 `data_processing` 以匹配相机和点云处理方式。

1. [划分示教](../dexmani_policy/datasets/episodes.py)时，`dataset.seed` 固定随机顺序，`dataset.max_train_episodes` 限制训练示教数，`dataset.val_episodes` 指定留出数。`dexmani.real.canonical` 格式的真机数据按 `source_episodes` 划分，同一示教的片段留在同一集合。
2. [采样窗口](../dexmani_policy/datasets/windows.py)只在回合内进行，边界用首帧或末帧补齐。[归一化](../dexmani_policy/datasets/demonstrations.py)只用训练集原始帧拟合，避免重叠窗口和补帧重复计权。
3. [在线增强](../dexmani_policy/datasets/augmentation.py)作用于训练观测。DP 的状态噪声加在归一化前的 `joint_state` 上，设 `dataset.augmentation_cfg.state=null` 可单独关闭。DexJoCo 默认关闭该项。

训练前可直接读取一个样本。

```python
from dexmani_policy.train import build_dataset, load_config

cfg = load_config("hand_query", ["task_name=pour", "dataset.max_train_episodes=1"])
sample = build_dataset(cfg)[0]
print({key: tuple(value.shape) for key, value in sample["obs"].items()})
print(tuple(sample["action"].shape))
```

Hand Query 默认只取 XYZ，因此点云形状为 `[2, 1024, 3]`，动作标签为 `[16, 19]`。时间维度与实际执行步数的关系见[从观测到动作](../README.md#从观测到动作)。

## 视觉权重

RGB 与点云融合使用 ViT 的局部图像特征，默认冻结 DINOv2-Small。DP 默认从头训练 ResNet-18，无需下载权重，也可切换到下表中的 ViT。

| [训练参数](../dexmani_policy/config/vision) | 预训练模型 | 下载命令 |
| --- | --- | --- |
| `vision=dinov2` | [DINOv2-Small](https://huggingface.co/facebook/dinov2-small) | `./scripts/download_pretrained.sh dinov2` |
| `vision=dinov3` | [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `./scripts/download_pretrained.sh dinov3` |
| `vision=siglip` | [SigLIP B/16](https://huggingface.co/google/siglip-base-patch16-224) | `./scripts/download_pretrained.sh siglip` |

[下载脚本](../scripts/download_pretrained.sh)和训练共用 `initialization.rgb` 指定的目录。已有权重时，可将它指向包含匹配的 `config.json` 和 `model.safetensors` 的目录。

## CordViP 接触标签

`pretrain/cordvip` 默认用接触分数和关节预测任务预训练编码器。[离线标注](../dexmani_policy/datasets/preprocess/contact_map.py)根据物体表面法向和手部点云计算 `contact_map`，每个物体点对应一个分数。已有标签时可跳过。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

- [编码器预训练](../dexmani_policy/datasets/variant/cordvip.py)读取生成的 `robot_data/dexmani_sim/cordvip/pour.zarr`，使用两组点云、关节状态和接触标签。
- 主策略 `cordvip` 读取原始 `robot_data/dexmani_sim/pour.zarr`，训练和推理均无需接触标签。
