# 示教数据与视觉权重

训练从 `robot_data/` 读取示教，视觉骨干的预训练权重放在 `data/pretrained/`。先按环境导出示教，再按[观测字段表](#各配方的观测)核对数据。使用 RGB 与点云融合时还要准备[视觉权重](#视觉权重)。以下命令在仓库根目录执行。

## 示教与动作空间

每个任务对应一个 Zarr v2 目录。下表列出两个单臂任务的默认路径。可以在[训练命令](../README.md#训练)中用 `zarr_path` 指定其他路径。

| 环境与机器人 | 示例路径 | 本体状态 | 默认动作目标 |
| --- | --- | --- | --- |
| DexManiSim · xArm7 + XHand | `robot_data/dexmani_sim/pour.zarr` | `joint_state`，19 个关节角 | `action`，手臂 7 维和手指 12 维关节目标 |
| DexJoCo · Panda + Allegro | `robot_data/dexjoco/water_plant.zarr` | `proprio`，末端位置、四元数和 16 个手指关节角，共 23 维 | `action_rotvec`，末端位置、旋转向量和 16 个手指关节目标，共 22 维 |

- 在 [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) 中用 `hdf5_to_zarr.py` 将 HDF5 示教导出到 `mimic_data/dataset/`，再把任务的 `.zarr` 目录放入 `robot_data/dexmani_sim/`。DP、DP3 和 ManiFlow 也支持 `action_key=action_ee`，用末端位置、6D 旋转和 12 个手指关节目标表示动作。
- 按 [DexJoCo 导出说明](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教)生成示教。`action_rotvec` 的末端目标在世界坐标系下，点云在机器人基座坐标系下。`action` 保留四元数形式的专家动作，供轨迹回放。

每个 `data/` 数组按时间拼接所有回合。第 `t` 行观测采集于执行第 `t` 行动作之前。`meta/episode_ends` 记录每个回合结束时的累计帧数。根属性 `task_name` 应与训练任务一致，`dt` 是以秒为单位的控制周期。

## 各配方的观测

下表列出各[策略配方](../README.md#策略配方)的默认观测。**本体状态**随环境选用 `joint_state` 或 `proprio`。

| 配方 | 从 Zarr 的 `data/` 读取 |
| --- | --- |
| `hand_query`、`sar_hq` | `point_cloud`、`eef_pose`、`fingertip_xyz`、`finger_tactile_force`。设 `policy.encoder.use_tactile=false` 可省略触觉力 |
| `dp` | `rgb`、本体状态 |
| `dp3`、`maniflow` | `point_cloud`、本体状态。DP3 默认取 XYZ，ManiFlow 取 XYZRGB |
| `cordvip` | `hand_pointcloud`、`object_pointcloud`、`joint_state`。默认的编码器预训练还需[接触标签](#cordvip-接触标签) |
| `flowmatch`、`sat`、`hantoken`、`dqrise`、`cola_flow`、`ldp_flow` | `point_cloud`、`rgb`、`camera_intrinsic`、`camera_extrinsic`、本体状态 |

两个示例数据集的 `point_cloud` 每帧为 `[1024, 6]`，前三列是 XYZ，后三列是取值在 `[0, 1]` 的 RGB。

**手部几何与触觉。** Hand Query 默认取点云的 XYZ。腕部位姿 `eef_pose` 由 3 维位置和 6D 旋转组成，与点云、指尖位置共用机器人基座坐标系。`fingertip_xyz` 和 `finger_tactile_force` 每帧均为 `[5, 3]`，手指顺序须一致。

**图像与点云对齐。** [RGBPointEncoder](../dexmani_policy/model/vision/rgb_point_encoder.py) 将局部点云中心投影到图像特征图。`rgb` 保存为 `uint8 [H, W, 3]`。内参对应原始图像，外参从点云坐标系变换到 OpenCV 相机坐标系。两者分别为按行展开的 3×3 和 3×4 矩阵。

## 从轨迹到训练样本

1. [划分示教](../dexmani_policy/dataset/episode_store.py)时，`dataset.seed` 决定原始示教的随机顺序，`dataset.max_train_episodes` 限制训练示教数，`dataset.val_episodes` 指定留出数。同一条真机示教的多个片段按 `source_episodes` 分在同一组。
2. [采样窗口](../dexmani_policy/dataset/sequence_dataset.py)只在单个回合内取帧。观测截至当前时刻，动作标签覆盖整个窗口。越过边界时重复首帧或末帧。
3. 新拟合的观测与动作归一化参数只使用训练集原始帧。重叠窗口和边界补帧不会改变各帧的权重。任务成功率来自[闭环评测](../README.md#闭环评测与回放)。

训练前可以用 [`build_dataset`](../dexmani_policy/train.py) 查看一个样本，无需启动模拟器。以下示例只读取一条训练示教。

```python
from dexmani_policy.train import build_dataset, load_config

cfg = load_config("hand_query", ["task_name=pour", "dataset.max_train_episodes=1"])
sample = build_dataset(cfg)[0]
print({key: tuple(value.shape) for key, value in sample["obs"].items()})
print(tuple(sample["action"].shape))
```

Hand Query 默认读取两帧观测，得到 `[2, 1024, 3]` 的点云和 `[16, 19]` 的动作标签。[训练和推理的时间对齐方式](../README.md#整体架构)决定了实际执行哪几步。

## 视觉权重

默认配方中，只有同时使用 RGB 和点云的策略需要下载视觉权重。它们默认冻结 DINOv2-Small，首次训练前运行 `./scripts/download_pretrained.sh` 即可。DP 从头训练 ResNet-18。

| 视觉骨干 | [下载命令](../scripts/download_pretrained.sh) | [训练配置](../dexmani_policy/config/vision) |
| --- | --- | --- |
| [DINOv2-Small](https://huggingface.co/facebook/dinov2-small) | `./scripts/download_pretrained.sh dinov2` | `vision=dinov2` |
| [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `./scripts/download_pretrained.sh dinov3` | `vision=dinov3` |
| [SigLIP B/16](https://huggingface.co/google/siglip-base-patch16-224) | `./scripts/download_pretrained.sh siglip` | `vision=siglip` |

下载脚本和训练共用视觉配方里的 `initialization.rgb` 路径。使用自备权重时，将其指向包含匹配的 `config.json` 与 `model.safetensors` 的目录。ViT 支持用 `policy.encoder.rgb.tune_mode` 选择 `freeze`、`full` 或 `lora`。

## CordViP 接触标签

[预训练 CordViP 编码器](../README.md#两阶段训练)时，先为每帧的物体点云生成 `contact_map`。已有带标签的示教时可跳过此步。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.dataset.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

[生成程序](../dexmani_policy/dataset/contact_map.py)将结果另存为 `robot_data/dexmani_sim/cordvip/pour.zarr`，供 `pretrain/cordvip` 读取。第二阶段的 `cordvip` 策略仍读取原始 `robot_data/dexmani_sim/pour.zarr`。
