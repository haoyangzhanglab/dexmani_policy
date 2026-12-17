# 示教数据与视觉权重

从[策略配方](../README.md#策略配方)确定环境和观测字段，再准备任务示教与所需的预训练权重。以下路径均相对于仓库根目录。

[示教与动作空间](#示教与动作空间) · [观测字段](#各配方的观测) · [视觉权重](#视觉权重) · [时间对齐](#观测与动作的时间对齐) · [示教预算](#留出集与示教预算) · [接触标签](#cordvip-接触标签)

## 示教与动作空间

每个任务使用一个 Zarr v2 目录。训练时，`eval` 选择[环境和动作空间](../dexmani_policy/configs/eval)，`task_name` 选择任务。数据放在其他位置时可指定 `zarr_path=/path/to/task.zarr`。

| 单臂示例 | DexManiSim · xArm7 + XHand | DexJoCo · Panda + Allegro |
| --- | --- | --- |
| 训练参数 | `eval=dexmani_sim task_name=pour` | `eval=dexjoco task_name=water_plant` |
| 示教目录 | `robot_data/dexmani_sim/pour.zarr` | `robot_data/dexjoco/water_plant.zarr` |
| 本体状态 | `joint_state`，7 个手臂和 12 个手指关节角，共 19 维 | `proprio`，末端位置、四元数（wxyz）和 16 个手指关节角，共 23 维 |
| 默认动作 | `action`，19 个关节目标 | `action_rotvec`，末端位置、旋转向量和 16 个手指关节目标，共 22 维 |
| 示例控制周期 | 约 62.5 ms | 20 ms |

- **DexManiSim** 用[转换脚本](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/data_process/hdf5_to_zarr.py)将 HDF5 示教转为 Zarr，将 `mimic_data/dataset/` 下的任务目录复制到 `robot_data/dexmani_sim/`。`dp`、`dp3` 和 `maniflow` 也支持 `action_key=action_ee`，用末端位置、6D 旋转和 12 个手指关节目标组成 21 维动作。
- **DexJoCo** 按[示教导出说明](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教)准备 `rand_obj` 数据。末端位姿使用世界坐标系，示例点云使用机器人基座坐标系。训练读取 `action_rotvec`，原始四元数动作保存在 `action`。

### Zarr 组织方式

`data/<字段名>` 沿时间拼接各回合，同一行对应同一控制步。`meta/episode_ends` 记录累计帧数，例如 `[100, 180]` 表示两个回合 `[0, 100)` 和 `[100, 180)`。

导出时保留任务名 `task_name`、控制周期 `dt`（秒）和动作空间 `action_space`。DexManiSim 使用 `joint`，通过 `meta/episode_seeds` 识别场景。DexJoCo 使用 `eef_rotvec`，按原始回合顺序识别示教，还需保留 `observation_timing=before_action`、`randomize` 和 `data_processing`。

## 各配方的观测

表中的本体状态对应上方的 `joint_state` 或 `proprio`。动作字段单独作为监督标签。

| 配方 | 观测字段 |
| --- | --- |
| `hand_query`、`sar_hq` | `point_cloud`、`eef_pose`、`fingertip_xyz`、`finger_tactile_force`。关闭触觉时可省略最后一项 |
| `dp` | `rgb`、本体状态 |
| `dp3`、`maniflow` | `point_cloud`、本体状态。前者默认取 XYZ，后者取 XYZRGB |
| `cordvip` | `hand_pointcloud`、`object_pointcloud`、`joint_state` |
| `flowmatch`、`sat`、`hantoken`、`dqrise`、`cola_flow`、`ldp_flow` | `rgb`、`point_cloud`、`camera_intrinsic`、`camera_extrinsic`、本体状态 |

两个示例的 `point_cloud` 均为每帧 `[1024, 6]`，前三列是 XYZ，后三列是取值在 `[0, 1]` 的 RGB。多模态观测还需保证空间和时间对齐。

- **手部与触觉**　点云、腕部位姿 `eef_pose` 和指尖位置使用机器人基座坐标系。指尖位置和触觉力均为 `[5, 3]`，按拇指到小指排列。触觉力来自上一控制周期，在各指尖局部坐标系中表示。设置 `policy.encoder.use_tactile=false` 可做无触觉消融。
- **图像与点云**　同一帧提供 `uint8 [H, W, 3]` 图像、点云和标定。内参是原图的 3×3 矩阵，外参是从点云坐标系到 OpenCV 相机坐标系的 3×4 矩阵，按行展开为 9 维和 12 维。带标定的图像在数据集缩放或裁剪时同步更新内参，禁用补边。

## 视觉权重

**语义点云策略**默认冻结 DINOv3-S/16，在一次前向中分别归一化第 6、12 层的图像块特征后取平均。切换到 DINOv2 时使用末层特征。按[视觉预设](../dexmani_policy/models/obs/rgb/presets.py)下载对应权重，已有本地权重时可指定 `initialization.rgb=/path/to/weights`。

| 训练参数 | 下载命令 | 默认权重目录 |
| --- | --- | --- |
| [`vision=dinov3`](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `./scripts/download_pretrained.sh` | `data/pretrained/dinov3-small` |
| [`vision=dinov2`](https://huggingface.co/facebook/dinov2-small) | `./scripts/download_pretrained.sh dinov2` | `data/pretrained/dinov2-small` |

**DP** 默认从头训练 ResNet18，无需下载权重。默认配方将图像等比缩放并居中补边，**网络输入为 224×224**。训练时，同一观测窗口共用随机裁剪位置，裁出 212×212 后再缩放到 224×224。验证和部署保留完整视野。续训和部署沿用断点中的预处理配置。

## 观测与动作的时间对齐

**`obs[t]` 是执行 `action[t]` 前的观测。** [数据集](../dexmani_policy/datasets/windows.py)从同一帧开始截取观测和动作标签。最后一帧观测对应标签索引 `n_obs_steps - 1`，因此推理返回 `horizon - n_obs_steps + 1` 步动作。

| 主策略默认值 | 观测帧数 `n_obs_steps` | 标签长度 `horizon` | 返回步数 `future_steps` | 每次执行 `n_action_steps` |
| --- | ---: | ---: | ---: | ---: |
| 除以下两项外的策略 | 2 | 16 | 15 | 8 |
| `cordvip` | 3 | 16 | 14 | 8 |
| `hantoken` | 2 | 33 | 32 | 16 |

以 FlowMatch 为例，时刻 `t` 使用 `t−1` 和 `t` 两帧观测。训练标签覆盖 `t−1` 到 `t+14`，推理返回 `t` 到 `t+14` 的动作。执行至 `t+7` 后，在 `t+8` 重新规划。

重规划间隔为 `n_action_steps × dt`。同样执行 8 步，在 `pour` 中约为 0.5 秒，在 `water_plant` 中为 0.16 秒。

窗口不跨回合，越界位置复制首帧或末帧。常规扩散与流匹配配方最多在末尾补 `n_action_steps - 1` 帧，补帧参与训练。HanToken 对每个真实时刻采样，只对有效的未来动作计算损失。

### 检查一个训练样本

```python
from dexmani_policy.train import build_dataset, load_config

cfg = load_config("hand_query", ["task_name=pour", "dataset.max_train_episodes=1"])
sample = build_dataset(cfg)[1]
print(sample["obs"]["point_cloud"].shape)  # [2, 1024, 3]
print(sample["action"].shape)              # [16, 19]
```

这个窗口只读取点云的 XYZ。`sample["action"][1]` 对应最后一帧观测之后要执行的第一个动作。

## 留出集与示教预算

[数据集](../dexmani_policy/datasets/episodes.py)先按示教来源划分训练集和留出集，再在各自回合内采样。真机数据 `dexmani.real.canonical` 按 `source_episodes` 分组，同一条示教的所有片段归入同一集合。新拟合的归一化参数只使用训练集原始帧，每帧计一次。

- **控制示教预算**　用 `dataset.max_train_episodes` 限制训练示教数。固定 `dataset.seed` 复用划分，改变 `training.seed` 做独立重复。
- **评估动作误差**　主策略默认 `dataset.val_episodes=0`。设为正数可留出示教。用 `build_dataset(policy.config, validation=True)` 恢复留出集，从索引 `n_obs_steps - 1` 开始对齐标签和预测，用 `action_valid` 排除补帧。
- **评估任务成功率**　在独立场景中做[闭环评测](../README.md#闭环评测与回放)，由环境判定每个回合是否成功。

### 两阶段训练如何计算示教数

[两阶段训练](../README.md#两阶段训练)按示教来源去重计数。默认要求第一阶段拟合和选模使用的示教均包含在主策略训练集内。同任务的主策略留出集始终隔离。

- **XHand 码本**　若总预算为 100 条，`pretrain/vqvae_xhand` 使用 90 条拟合和默认的 10 条选模，`dqrise` 使用 100 条训练。两阶段使用相同的示教文件和 `dataset.seed`。
- **时序 VAE**　两阶段使用相同任务、训练示教和时间窗口。条件时序 VAE 还需读取点云与本体状态。
- **迁移实验**　DQ-RISE 或 CordViP 使用额外示教时，主策略加 `+initialization.allow_extra_demos=true`，报告预算时计入额外示教。

## CordViP 接触标签

使用接触监督预训练 CordViP 编码器时，先用[标注程序](../dexmani_policy/datasets/preprocess/contact_map.py)为物体点云生成接触分数。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

`pretrain/cordvip` 读取生成的 `robot_data/dexmani_sim/cordvip/pour.zarr`。主策略 `cordvip` 继续读取原始 `robot_data/dexmani_sim/pour.zarr`。
