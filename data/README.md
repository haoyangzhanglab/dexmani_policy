# 示教数据与视觉权重

先按环境准备任务的 Zarr 示教，再按[策略配方](../README.md#策略配方)核对观测字段。使用 RGB 与点云融合的策略还需准备[视觉权重](#视觉权重)。以下命令均在仓库根目录执行。

## 示教与动作空间

每个任务使用一个 Zarr v2 目录。`task_name` 与示教中记录的任务名一致。若同一任务有多个数据版本，用 `zarr_path` 指向所选目录。

| 环境与数据来源 | 默认路径 | 单臂本体状态 | 单臂动作目标 |
| --- | --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) · xArm7 + XHand | `robot_data/dexmani_sim/<任务>.zarr` | `joint_state`，19 维关节角 | `action`，7 个手臂和 12 个手指关节的目标角度 |
| [DexJoCo](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) · Panda + Allegro | `robot_data/dexjoco/<任务>.zarr` | `proprio`，末端位置、四元数和 16 个手指关节角，共 23 维 | `action_rotvec`，末端位置、旋转向量和 16 个手指关节目标，共 22 维 |

- **DexManiSim** 是主策略的默认环境。将模拟器从 HDF5 导出的 `mimic_data/dataset/pour.zarr` 放到 `robot_data/dexmani_sim/`。DP、DP3 和 ManiFlow 也可用 `action_key=action_ee` 学习末端位置、6D 旋转和 12 个手指关节目标。
- **DexJoCo** 的示例任务为 `water_plant`。训练主策略时加 `+eval=dexjoco_env`。示教中的 `action` 使用四元数，供专家轨迹回放。策略训练和闭环控制都使用 `action_rotvec`。

## 各配方的观测

表中列出默认配方读取的 `data/` 字段。「本体状态」对应上表中的 `joint_state` 或 `proprio`。

| 策略配方 | 观测字段 |
| --- | --- |
| `hand_query`、`sar_hq` | `point_cloud`、`eef_pose`、`fingertip_xyz`、`finger_tactile_force`。设置 `agent.encoder.use_tactile=false` 后可省略触觉力 |
| `dp` | `rgb` 和本体状态 |
| `dp3`、`maniflow` | `point_cloud` 和本体状态。DP3 取 XYZ，ManiFlow 取 XYZRGB |
| `cordvip` | `hand_pointcloud`、`object_pointcloud`、`joint_state`。预训练编码器时另需 `contact_map` |
| `flowmatch`、`sat`、`hantoken`、`dqrise`、`cola_flow`、`ldp_flow` | `point_cloud`、`rgb`、`camera_intrinsic`、`camera_extrinsic` 和本体状态 |

两个示例任务的 `point_cloud` 每帧为 `[1024, 6]`，前三列是 XYZ，后三列是取值在 `[0, 1]` 的 RGB。**Hand Query** 使用基座坐标系下的点云、腕部位姿和五个指尖的位置。`fingertip_xyz` 与 `finger_tactile_force` 每帧均为 `[5, 3]`，手指顺序须一致。

**RGB 与点云融合**将点云局部区域的中心[投影到图像特征图](../dexmani_policy/agents/encoders/rgb_point.py)。Zarr 中的 `rgb` 为 `uint8 [H, W, 3]`。内参对应原始 RGB 图像，外参从点云坐标系变换到 OpenCV 相机坐标系。两者分别按行展开为 9 维和 12 维向量。

## 从轨迹到训练样本

每个 `data/` 数组沿时间轴拼接各回合。第 `t` 行观测采集于执行第 `t` 行动作之前。`meta/episode_ends` 记录各回合结束时的累计帧数，根属性 `dt` 记录控制周期，单位为秒。

1. [划分示教](../dexmani_policy/datasets/episode_store.py)时按原始示教分组。同一次真机示教的多个片段始终在同一组。`dataset.seed` 决定分组后的随机顺序，`dataset.max_train_episodes` 限制训练组数，`dataset.val_episodes` 指定留出组数。
2. [采样窗口](../dexmani_policy/datasets/windows.py)只在单个回合内取帧，越界时重复首帧或末帧。观测截至当前时刻，动作覆盖整个训练窗口。
3. 新拟合的归一化统计量只使用原始训练帧。窗口重叠和边界补帧不会增加某一帧的权重。主策略训练排除留出组，任务成功率通过[闭环评测](../README.md#闭环评测与回放)计算。

可用 [`build_dataset`](../dexmani_policy/training/data.py) 在训练前查看一个样本。以 `pour` 上的 Hand Query 为例，样本包含 2 帧观测和形状为 `[16, 19]` 的动作序列。

```python
from dexmani_policy.training.config import load_config
from dexmani_policy.training.data import build_dataset

cfg = load_config("hand_query", ["task_name=pour", "dataset.max_train_episodes=1"])
sample = build_dataset(cfg)[0]
print({key: tuple(value.shape) for key, value in sample["obs"].items()})
print(tuple(sample["action"].shape))
```

## 视觉权重

[RGB 与点云融合配方](../dexmani_policy/configs/base/rgb_point.yaml)默认冻结 DINOv2-Small。首次训练前运行 `./scripts/download_pretrained.sh`，文件齐全时可离线复用。DP 默认从头训练 ResNet-18，无需下载这些权重。

| 视觉骨干 | [下载参数](../scripts/download_pretrained.sh) | `agent.encoder.rgb_backbone_name` | `initialization.rgb` |
| --- | --- | --- | --- |
| [DINOv2-Small](https://huggingface.co/facebook/dinov2-small) | `dinov2`（默认） | `dino` | `data/pretrained/dinov2-small` |
| [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `dinov3` | `dinov3` | `data/pretrained/dinov3-small` |
| [SigLIP B/16](https://huggingface.co/google/siglip-base-patch16-224) | `siglip` | `siglip` | `data/pretrained/siglip-base-patch16-224` |

更换骨干时同时选择模型和权重目录。例如，在 DexJoCo 上用 DINOv3 训练 FlowMatch。

```bash
./scripts/download_pretrained.sh dinov3
python -m dexmani_policy.train --config-name=flowmatch +eval=dexjoco_env \
  task_name=water_plant agent.encoder.rgb_backbone_name=dinov3 \
  initialization.rgb=data/pretrained/dinov3-small
```

## CordViP 接触标签

仅在[预训练 CordViP 编码器](../README.md#两阶段训练)时生成接触标签。下列命令从原始示教生成 `robot_data/dexmani_sim/cordvip/pour.zarr`。已有对应的带标签示教时可跳过。第二阶段的策略训练仍读取原始 `pour.zarr`。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```
