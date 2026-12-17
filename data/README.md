# 示教数据与视觉权重

先按环境导出示教，再按[策略配方](../README.md#策略配方)核对观测字段。Hand Query 只需示教，FlowMatch 等语义点云策略还需准备视觉权重。以下路径与命令均以仓库根目录为起点。

[示教与动作空间](#示教与动作空间) · [观测字段](#各配方的观测) · [时间对齐](#观测与动作的时间对齐) · [示教预算](#留出集与示教预算) · [视觉权重](#视觉权重) · [接触标签](#cordvip-接触标签)

## 示教与动作空间

一个任务对应一个 Zarr v2 目录。`eval` 选择环境和默认动作空间，`task_name` 选择任务。数据放在其他位置时，用 `zarr_path=/path/to/task.zarr` 指定目录。

| 项目 | DexManiSim · xArm7 + XHand | DexJoCo · Panda + Allegro |
| --- | --- | --- |
| 导出方式 | 用 [HDF5 转换脚本](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/data_process/hdf5_to_zarr.py)转换后，从 `mimic_data/dataset/` 复制任务目录 | 按[示教导出说明](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教)导出 `rand_obj` 示教 |
| 训练参数 | `eval=dexmani_sim task_name=pour` | `eval=dexjoco task_name=water_plant` |
| 示例路径 | `robot_data/dexmani_sim/pour.zarr` | `robot_data/dexjoco/water_plant.zarr` |
| 本体状态 | `joint_state`，7 个手臂关节角和 12 个手指关节角，共 19 维 | `proprio`，末端位置、四元数（wxyz）和 16 个手指关节角，共 23 维 |
| 默认动作 | `action`，19 个关节目标 | `action_rotvec`，末端位置、旋转向量和 16 个手指关节目标，共 22 维 |
| 示例控制周期 | 约 62.5 ms | 20 ms |

DexManiSim 的 `dp`、`dp3` 和 `maniflow` 还支持 `action_key=action_ee`，用末端位置、6D 旋转和 12 个手指关节目标组成 21 维动作。DexJoCo 的末端位姿在世界坐标系中表示，示例点云在机器人基座坐标系中表示。

### Zarr 组织方式

`data/<字段名>` 沿时间拼接各回合，同一行对应同一控制步。`meta/episode_ends` 记录累计帧数，例如 `[100, 180]` 表示两个回合 `[0, 100)` 和 `[100, 180)`。

导出时保留根属性 `task_name`、`dt`（秒）和 `action_space`。DexManiSim 用 `joint` 和 `meta/episode_seeds` 标识动作空间与场景。DexJoCo 用 `eef_rotvec`，按原始回合顺序识别示教，还需保留 `observation_timing=before_action`、`randomize` 和 `data_processing`。

## 各配方的观测

| 配方 | 所需观测 |
| --- | --- |
| `hand_query`、`sar_hq` | `point_cloud`、`eef_pose`、`fingertip_xyz`、`finger_tactile_force`。设 `policy.encoder.use_tactile=false` 时可省略触觉 |
| `dp` | `rgb`、本体状态 |
| `dp3`、`maniflow` | `point_cloud`、本体状态。前者默认取 XYZ，后者取 XYZRGB |
| `cordvip` | `hand_pointcloud`、`object_pointcloud`、`joint_state` |
| `flowmatch`、`sat`、`hantoken`、`dqrise`、`cola_flow`、`ldp_flow` | `point_cloud`、`rgb`、`camera_intrinsic`、`camera_extrinsic`、本体状态 |

两份示例的 `point_cloud` 每帧为 `[1024, 6]`，前三列为 XYZ，后三列为取值在 `[0, 1]` 的 RGB。Hand Query 的点云、腕部位姿和指尖位置均在基座坐标系下表示。指尖位置和触觉力均为 `[5, 3]`，按拇指到小指排列。触觉力来自上一控制周期，在各指尖局部坐标系中表示。

### 图像与相机标定

示教和部署均传入 `uint8 [H, W, 3]` 的 RGB 原图。编码器负责像素缩放和 ImageNet 标准化。DexManiSim 评测按训练原图尺寸渲染。

语义点云要求点云与图像时间同步，标定对应采集该帧 RGB 的相机。`camera_intrinsic` 是原图的 3×3 内参，`camera_extrinsic` 是从点云坐标系到 OpenCV 相机坐标系的 3×4 外参，按行展开为 9 维和 12 维。

部署时，带标定的原图高宽须与训练一致。若在相机端缩放图像，按每个轴的缩放比例 `s` 同步更新焦距 `f' = s f` 和主点 `c' = (c + 0.5) s − 0.5`。只调整模型输入尺寸时，保留原图和原内参。

## 观测与动作的时间对齐

**`obs[t]` 是执行 `action[t]` 前的观测。** [采样窗口](../dexmani_policy/datasets/windows.py)中的观测和动作标签从同一帧开始。推理从最后一帧观测对应的动作开始返回，故 `future_steps = horizon - n_obs_steps + 1`。

| 主策略 | 观测帧数 `n_obs_steps` | 标签长度 `horizon` | 返回步数 `future_steps` | 执行步数 `n_action_steps` |
| --- | ---: | ---: | ---: | ---: |
| 大多数配方 | 2 | 16 | 15 | 8 |
| `cordvip` | 3 | 16 | 14 | 8 |
| `hantoken` | 2 | 33 | 32 | 16 |

以 FlowMatch 为例，模型看 `t−1` 和 `t` 两帧，训练标签覆盖 `t−1` 至 `t+14`。推理返回 `t` 至 `t+14` 的动作，执行到 `t+7`，在 `t+8` 重新规划。同样执行 8 步，在 `pour` 中约为 0.5 秒，在 `water_plant` 中为 0.16 秒。

窗口不跨回合，越界位置复制首帧或末帧。常规扩散和流匹配策略将补帧纳入训练，HanToken 只监督有效的未来动作。计算留出集动作误差时，从标签索引 `n_obs_steps - 1` 开始与预测对齐，用 `action_valid` 排除补帧。

### 检查一个训练样本

以下示例只读取一条示教。Hand Query 取点云的 XYZ，`sample["action"][1]` 是当前要执行的第一个动作。

```python
from dexmani_policy.train import build_dataset, load_config

cfg = load_config("hand_query", ["task_name=pour", "dataset.max_train_episodes=1"])
sample = build_dataset(cfg)[1]
print(sample["obs"]["point_cloud"].shape)  # [2, 1024, 3]
print(sample["action"].shape)              # [16, 19]
```

## 留出集与示教预算

[数据集](../dexmani_policy/datasets/episodes.py)先按原始示教划分，再采样窗口。同一条真机示教的所有片段归入同一集合。归一化参数只用训练集拟合。

- `dataset.max_train_episodes` 限制训练示教数。主策略默认 `dataset.val_episodes=0`，设为正数可留出示教。
- 固定 `dataset.seed` 复用划分，改变 `training.seed` 做独立重复。任务成功率通过独立场景的[闭环评测](../README.md#闭环评测与回放)统计。
- [两阶段训练](../README.md#两阶段训练)按示教来源去重。默认情况下，预训练拟合和选模用到的示教都须包含在主策略训练集内。时序 VAE 与主策略应使用相同任务、训练示教和时间窗口。

例如，XHand 码本总预算为 100 条时，两阶段使用相同数据和 `dataset.seed`。`pretrain/vqvae_xhand` 设 `dataset.max_train_episodes=90`，另用默认的 10 条选模。`dqrise` 设 `dataset.max_train_episodes=100`。

## 视觉权重

DP 默认从头训练 ResNet18。语义点云默认冻结 DINOv3-S/16，取末层图像块特征做空间融合。按[视觉预设](../dexmani_policy/models/obs/rgb/presets.py)下载 DINO 权重，已有权重可用 `initialization.rgb=/path/to/weights` 指定目录。

| 训练参数 | 下载命令 | 默认权重目录 |
| --- | --- | --- |
| [`vision=dinov3`](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `./scripts/download_pretrained.sh` | `data/pretrained/dinov3-small` |
| [`vision=dinov2`](https://huggingface.co/facebook/dinov2-small) | `./scripts/download_pretrained.sh dinov2` | `data/pretrained/dinov2-small` |

### RGB 对照实验

两条路径都保留全图，不裁剪。默认采用双线性插值，模型输入均为 224×224。调色只在训练时生效，同一观测窗口的各帧共用调色参数。

| 默认设置 | DP | 语义点云 |
| --- | --- | --- |
| 缩放 | 等比缩放，调色后居中补黑边 | 直接缩放到目标高宽 |
| 抗锯齿 `policy.encoder.rgb.antialias` | 开 | 关 |
| 调色概率 `dataset.rgb_color_aug.prob` | `0.1`，扰动亮度、对比度、饱和度和色相 | `0`，改为 `0.1` 可启用亮度扰动 |

- **更换 DP 骨干**　`vision=resnet18_imagenet` 使用冻结的 ImageNet ResNet18，`vision=dinov3` 使用冻结的 DINOv3，默认对图像块求平均。
- **比较 DP 读出方式**　用 ResNet18 时，两组均设 `policy.encoder.rgb.out_dim=64`。基线使用平均池化，另一组加 `policy.encoder.rgb.readout=spatial_softmax`，默认提取 32 个关键点。
- **调整 DINO 输入尺寸**　`policy.encoder.rgb.image_size` 按高、宽填写，均须是图像块边长的整数倍。例如 DINOv3 用 `[192,256]`、DINOv2 用 `[168,224]`，都得到 12×16 个图像块。

## CordViP 接触标签

仅在预训练 CordViP 编码器时，先为物体点云[生成接触分数](../dexmani_policy/datasets/preprocess/contact_map.py)。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

`pretrain/cordvip` 读取生成的 `robot_data/dexmani_sim/cordvip/pour.zarr`，主策略 `cordvip` 继续读取原始示教。
