# 示教数据与视觉权重

从[策略配方](../README.md#策略配方)确定观测字段，再准备对应任务的示教。**示教放在 `robot_data/`，视觉权重放在 `data/pretrained/`**。下文的路径和命令均以仓库根目录为准。

[选择数据源](#示教与动作空间) · [核对观测](#各配方的观测) · [理解时间窗口](#观测与动作的时间对齐) · [划分示教](#留出集与示教预算) · [准备视觉权重](#视觉权重) · [生成接触标签](#cordvip-接触标签)

## 示教与动作空间

每个任务使用一个 Zarr v2 目录。[环境配置](../dexmani_policy/configs/eval)决定默认数据路径和动作表示，`task_name` 选择任务。示教放在其他位置时，训练命令可加 `zarr_path=/path/to/task.zarr`。

| 单臂示例 | DexManiSim · xArm7 + XHand | DexJoCo · Panda + Allegro |
| --- | --- | --- |
| 训练参数 | `eval=dexmani_sim task_name=pour` | `eval=dexjoco task_name=water_plant` |
| 示教目录 | `robot_data/dexmani_sim/pour.zarr` | `robot_data/dexjoco/water_plant.zarr` |
| 本体状态 | `joint_state`，7 个手臂关节角和 12 个手指关节角，共 19 维 | `proprio`，末端位置、四元数（wxyz）和 16 个手指关节角，共 23 维 |
| 默认动作 | `action`，19 个关节目标 | `action_rotvec`，末端位置、旋转向量和 16 个手指关节目标，共 22 维 |
| 示例控制周期 `dt` | 约 62.5 ms | 20 ms |

**DexManiSim** 用[转换脚本](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/data_process/hdf5_to_zarr.py)将 HDF5 示教转为 Zarr，把 `mimic_data/dataset/` 下的任务目录复制到 `robot_data/dexmani_sim/`。`dp`、`dp3` 和 `maniflow` 也可用 `action_key=action_ee` 训练末端控制，21 维动作由位置、6D 旋转和 12 个手指关节目标组成。

**DexJoCo** 按[示教导出说明](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教)准备 `rand_obj` 数据。末端位姿使用世界坐标系，点云使用机器人基座坐标系。训练读取 `action_rotvec`，原始四元数动作保存在 `action`。

### Zarr 组织方式

- `data/<字段名>` 沿时间拼接各回合，所有字段的第 `t` 行对应同一控制步。`meta/episode_ends` 记录累计帧数，例如 `[100, 180]` 表示两个回合 `[0, 100)` 和 `[100, 180)`。
- 保留根属性 `task_name`、`dt`（秒）和 `action_space`。DexManiSim 导出为 `joint`，DexJoCo 导出为 `eef_rotvec`，后者还需保留 `observation_timing=before_action`、`randomize` 和 `data_processing`。
- DexManiSim 用 `meta/episode_seeds` 识别场景，裁剪或重排回合时须同步更新。DexJoCo 按原始回合顺序识别示教。

## 各配方的观测

下表中的本体状态对应上面的 `joint_state` 或 `proprio`。每个配方还会读取所选动作字段作为监督标签。

| 配方 | 观测字段 |
| --- | --- |
| `hand_query`、`sar_hq` | `point_cloud`、`eef_pose`、`fingertip_xyz`、`finger_tactile_force`。设 `policy.encoder.use_tactile=false` 可省略触觉 |
| `dp` | `rgb`、本体状态 |
| `dp3`、`maniflow` | `point_cloud`、本体状态。前者默认取 XYZ，后者取 XYZRGB |
| `cordvip` | `hand_pointcloud`、`object_pointcloud`、`joint_state` |
| `flowmatch`、`sat`、`hantoken`、`dqrise`、`cola_flow`、`ldp_flow` | `rgb`、`point_cloud`、`camera_intrinsic`、`camera_extrinsic`、本体状态 |

两个示例的 `point_cloud` 每帧均为 `[1024, 6]`，前三列为 XYZ，后三列为取值在 `[0, 1]` 的 RGB。融合多种观测时，还需核对坐标系和字段顺序。

- [Hand Query](../dexmani_policy/models/obs/fusion/hand_query.py) 使用基座坐标系下的点云、腕部位姿 `eef_pose`（位置和 6D 旋转）与指尖位置。指尖位置和[触觉力](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/sensors/tactile.py)均为 `[5, 3]`，按拇指到小指排列。触觉力在各指尖的局部坐标系下表示，来自上一控制周期，模拟器已做归一化。
- [RGB 与点云融合](../dexmani_policy/models/obs/fusion/semantic_point.py)需要同一时刻的 `uint8 [H, W, 3]` 图像、点云和相机标定。内参是原图的 3×3 矩阵，外参是从点云坐标系到 OpenCV 相机坐标系的 3×4 矩阵，按行展开后分别为 9 维和 12 维。

## 观测与动作的时间对齐

**`obs[t]` 是执行 `action[t]` 前的观测。** [数据集](../dexmani_policy/datasets/windows.py)从同一帧开始截取观测和动作标签。最后一帧观测对应标签索引 `n_obs_steps - 1`，推理从该位置起返回 `horizon - n_obs_steps + 1` 步动作。

| 默认配方 | 观测帧数 `n_obs_steps` | 标签长度 `horizon` | 返回步数 `future_steps` | 每次执行 `n_action_steps` |
| --- | ---: | ---: | ---: | ---: |
| `hand_query` 等 10 个策略 | 2 | 16 | 15 | 8 |
| `cordvip` | 3 | 16 | 14 | 8 |
| `hantoken` | 2 | 33 | 32 | 16 |

以 Hand Query 在时刻 `t` 做一次决策为例。

| 阶段 | 时间范围 | 含义 |
| --- | --- | --- |
| 输入观测 | `t−1` 到 `t` | 最近两帧 |
| 训练标签 | `t−1` 到 `t+14` | 含一步历史动作 |
| 推理返回 | `t` 到 `t+14` | 从当前动作开始 |
| 环境执行 | `t` 到 `t+7` | 到 `t+8` 时根据新观测重新规划 |

重规划间隔为 `n_action_steps × dt`。同样执行 8 步，在 `pour` 中约为 0.5 秒，在 `water_plant` 中为 0.16 秒。

窗口始终限制在单个回合内。越界位置复制首帧或末帧。常规扩散与流匹配配方最多在末尾补 `n_action_steps - 1` 帧，补帧参与训练。HanToken 为每个真实时刻采样，只对有效的未来动作计算损失。

### 检查一个训练样本

```python
from dexmani_policy.train import build_dataset, load_config

cfg = load_config("hand_query", ["task_name=pour", "dataset.max_train_episodes=1"])
sample = build_dataset(cfg)[1]
print(sample["obs"]["point_cloud"].shape)  # [2, 1024, 3]
print(sample["action"].shape)              # [16, 19]
```

这里读取第二个窗口，`sample["action"][1]` 对应当前动作。原始点云有 6 个通道，Hand Query 默认只读 XYZ。

## 留出集与示教预算

[数据集](../dexmani_policy/datasets/episodes.py)先按来源划分示教，再在各自回合内采样。真机数据 `dexmani.real.canonical` 按 `source_episodes` 分组，同一条示教的所有片段始终属于同一集合。新拟合的观测和动作归一化参数只使用训练集原始帧，每帧计一次。

| 研究目的 | 实验设置 |
| --- | --- |
| 固定示教预算 | `dataset.max_train_episodes` 限制训练示教数。固定 `dataset.seed` 复用划分，改变 `training.seed` 做独立重复 |
| 衡量离线动作误差 | 主策略默认 `dataset.val_episodes=0`。训练时设为正数可留出示教，训练过程不会自动用留出集选模 |
| 衡量任务成功率 | 在独立场景中做[闭环评测](../README.md#闭环评测与回放)，由环境判定每个回合是否成功 |

计算离线误差时，在能访问原始示教的机器上[加载策略](../README.md#部署与扩展)，用 `build_dataset(policy.config, validation=True)` 恢复留出集。将动作标签和 `action_valid` 从索引 `n_obs_steps - 1` 开始截取，与预测对齐。只统计有效动作，末端位置、旋转和手指关节角分别报告误差。

### 两阶段训练如何计算示教数

[两阶段训练](../README.md#两阶段训练)按示教来源去重计数。默认要求第一阶段拟合和选模使用的示教都在主策略训练集内，主策略的同任务留出集始终隔离。

- 训练 **XHand 码本**时，两阶段使用相同的示教文件和 `dataset.seed`。若总预算为 100 条，给 `pretrain/vqvae_xhand` 设置 `dataset.max_train_episodes=90`，保留默认的 10 条选模示教。给 `dqrise` 设置 `dataset.max_train_episodes=100`，覆盖前述两部分。
- 训练**时序 VAE** 时，两阶段使用相同任务、训练示教和时间窗口。条件 VAE 还需读取点云与本体状态。
- 在**迁移实验**中，若 DQ-RISE 或 CordViP 需要额外示教，在主策略命令中加 `+initialization.allow_extra_demos=true`。总预算为 `train_demos + extra_demos`。

## 视觉权重

`dp` 默认用 `vision=resnet18` 从头训练。RGB 与点云融合的六个配方需要图像块特征，默认使用冻结的 DINOv2-Small。按[视觉预设](../dexmani_policy/models/obs/rgb/presets.py)下载对应权重即可。

| 训练参数 | 下载命令 | 默认权重目录 |
| --- | --- | --- |
| [`vision=dinov2`](https://huggingface.co/facebook/dinov2-small) | `./scripts/download_pretrained.sh dinov2` | `data/pretrained/dinov2-small` |
| [`vision=dinov3`](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `./scripts/download_pretrained.sh dinov3` | `data/pretrained/dinov3-small` |

已有匹配的本地权重时，用 `initialization.rgb=/path/to/weights` 指向权重目录。

## CordViP 接触标签

只有使用接触监督预训练 CordViP 编码器时才需要 `contact_map`。以 `pour` 为例，[标注程序](../dexmani_policy/datasets/preprocess/contact_map.py)根据物体表面法向和手部点云计算每个物体点的接触分数。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

`pretrain/cordvip` 读取生成的 `robot_data/dexmani_sim/cordvip/pour.zarr`。主策略 `cordvip` 继续读取原始 `robot_data/dexmani_sim/pour.zarr`。
