# 示教数据与视觉权重

从项目根目录运行命令。`robot_data/` 存放示教，`data/pretrained/` 存放外部视觉权重。自己训练的码本、VAE 和编码器保存在 `experiments/`，用法见[两阶段训练](../README.md#两阶段训练)。

## 选择示教

每个任务对应一个 Zarr 2 目录。`task_name` 选择任务，`zarr_path` 可指定同一任务的其他数据版本。训练策略时，环境配方同时决定数据路径、动作表示和闭环评测环境。

| 环境 | 示例路径 | 单臂动作目标 |
| --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) · xArm7 + XHand | `robot_data/dexmani_sim/pour.zarr` | `action`，7 个手臂关节和 12 个手指关节的目标角度 |
| [DexJoCo](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) · Panda + Allegro | `robot_data/dexjoco/water_plant.zarr` | `action_rotvec`，末端位置 3 维、旋转向量 3 维和 16 个手指关节目标 |

- **DexManiSim** 是默认环境。将模拟器从 HDF5 转出的 `mimic_data/dataset/<任务>.zarr` 放到 `robot_data/dexmani_sim/`。DP、DP3 和 ManiFlow 还可用 `action_key=action_ee` 学习末端位置、6D 旋转和 12 个手指关节角。
- 在 **DexJoCo** 上训练策略时加 `+eval=dexjoco_env`。监督目标用 `action_rotvec`，数据中的 `action` 以四元数表示旋转，供专家轨迹回放。

## 按配方准备观测

下表列出默认配方读取的字段。本体状态在 DexManiSim 中为 `joint_state`，在 DexJoCo 中为 `proprio`。

| 配方 | 观测字段 |
| --- | --- |
| `hand_query`、`sar_hq` | `point_cloud`、`eef_pose`、`fingertip_xyz`、`finger_tactile_force`。关闭触觉时可省略最后一项 |
| `dp` | `rgb` 和本体状态 |
| `dp3`、`maniflow` | `point_cloud` 和本体状态。DP3 默认取 XYZ，ManiFlow 取 XYZRGB |
| `cordvip` | `hand_pointcloud`、`object_pointcloud`、`joint_state`。仅编码器预训练需要 `contact_map` |
| `flowmatch`、`sat`、`dqrise`、`hantoken`、`cola_flow`、`ldp_flow` | `point_cloud`、`rgb`、`camera_intrinsic`、`camera_extrinsic` 和本体状态 |

[融合模块](../dexmani_policy/agents/obs_encoder/rgb_point.py)将点云局部区域的中心投影到图像特征图。RGB 使用 `uint8`，每帧形状为 `[H, W, 3]`。内参对应原始 RGB 图像，外参将点云坐标变换到 OpenCV 相机坐标系。两个矩阵按行展开，分别为 9 维和 12 维。

## 视觉权重

[RGB 与点云联合编码的配方](../dexmani_policy/configs/rgb_point.yaml)默认冻结 DINOv2-Small。首次训练前运行 `./scripts/download_pretrained.sh` 即可。DP 默认从头训练 ResNet-18，无需下载这些权重。

| 视觉骨干 | [下载脚本](../scripts/download_pretrained.sh)的参数 | `agent.encoder.rgb_backbone_name` | `initialization.rgb` |
| --- | --- | --- | --- |
| [DINOv2-Small](https://huggingface.co/facebook/dinov2-small) | `dinov2`（默认） | `dino` | `data/pretrained/dinov2-small` |
| [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `dinov3` | `dinov3` | `data/pretrained/dinov3-small` |
| [SigLIP B/16](https://huggingface.co/google/siglip-base-patch16-224) | `siglip` | `siglip` | `data/pretrained/siglip-base-patch16-224` |

更换骨干时同时指定模型名和权重目录。例如，在 DexJoCo 上用 DINOv3 训练 FlowMatch。

```bash
./scripts/download_pretrained.sh dinov3
python -m dexmani_policy.train --config-name=flowmatch +eval=dexjoco_env \
  task_name=water_plant agent.encoder.rgb_backbone_name=dinov3 \
  initialization.rgb=data/pretrained/dinov3-small
```

## 时间对齐与数据划分

- 每个 Zarr 目录内，`data/` 下的各字段沿时间轴拼接。第 `t` 行观测对应执行第 `t` 行动作之前的状态。`meta/episode_ends` 记录各段示教的累计帧数，采样窗口在段内补帧。根属性 `dt` 表示控制周期，单位为秒。
- [数据划分](../dexmani_policy/datasets/split.py)先按示教来源分组，再由 `dataset.seed` 决定顺序。同一次真机示教切出的片段始终属于同一组。`dataset.max_train_episodes` 限制训练组数，`dataset.val_episodes` 指定留出组数。
- 归一化统计量只用训练数据拟合。主策略训练会排除留出示教，效果通过[闭环评测](../README.md#闭环评测与回放)衡量。比较不同配方时保持示教集合和 `dataset.seed` 一致。
