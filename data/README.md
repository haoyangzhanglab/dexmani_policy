# 示教数据与视觉权重

[选好策略](../README.md#策略配方)后，把任务示教放到 `robot_data/`，按配方准备[视觉权重](#视觉权重)或 [CordViP 接触标签](#cordvip-接触标签)。以下路径和命令均以仓库根目录为准。

## 示教与动作空间

每个任务对应一个 Zarr v2 目录。[环境配置](../dexmani_policy/configs/eval)与 `task_name` 共同确定默认路径。数据存放在其他位置时，可用 `zarr_path=/path/to/task.zarr` 指定目录。

| 单臂示例 | DexManiSim · xArm7 + XHand | DexJoCo · Panda + Allegro |
| --- | --- | --- |
| 训练参数 | `eval=dexmani_sim task_name=pour` | `eval=dexjoco task_name=water_plant` |
| 示教目录 | `robot_data/dexmani_sim/pour.zarr` | `robot_data/dexjoco/water_plant.zarr` |
| 本体状态 | `joint_state`，7 个手臂关节角和 12 个手指关节角，共 19 维 | `proprio`，末端位置、四元数（wxyz）和 16 个手指关节角，共 23 维 |
| 默认动作 | `action`，19 个关节目标 | `action_rotvec`，末端位置、旋转向量和 16 个手指关节目标，共 22 维 |
| 控制周期 `dt` | 约 62.5 ms | 20 ms |
| Zarr 根属性 `action_space` | `joint` | `eef_rotvec` |

- **DexManiSim** 用[上游转换脚本](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/data_process/hdf5_to_zarr.py)将 HDF5 示教转换为 Zarr，把 `mimic_data/dataset/` 下的任务目录复制到 `robot_data/dexmani_sim/`。DP、DP3 和 ManiFlow 还支持 `action_key=action_ee`，共 21 维，包含末端位置、6D 旋转和 12 个手指关节目标。
- **DexJoCo** 按[上游导出说明](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教)准备 `rand_obj` 示教。末端位姿使用世界坐标系，点云使用机器人基座坐标系。原始 `action` 用四元数表示旋转，训练读取 `action_rotvec`。

保留导出器写入的根属性，包括 `task_name`、`dt`（秒）和 `action_space`。DexJoCo 还会读取 `observation_timing=before_action`、`randomize` 和 `data_processing`。

## 各配方的观测

下表中的「本体状态」对应 `joint_state` 或 `proprio`。

| 策略 | 观测字段 |
| --- | --- |
| `hand_query`、`sar_hq` | `point_cloud`、`eef_pose`、`fingertip_xyz`、`finger_tactile_force`。设 `policy.encoder.use_tactile=false` 可省略触觉 |
| `dp` | `rgb`、本体状态 |
| `dp3`、`maniflow` | `point_cloud`、本体状态。DP3 默认取 XYZ，ManiFlow 取 XYZRGB |
| `cordvip` | `hand_pointcloud`、`object_pointcloud`、`joint_state` |
| `flowmatch`、`sat`、`hantoken`、`dqrise`、`cola_flow`、`ldp_flow` | `rgb`、`point_cloud`、`camera_intrinsic`、`camera_extrinsic`、本体状态 |

两份示例的 `point_cloud` 每帧均为 `[1024, 6]`，前三列是 XYZ，后三列是取值在 `[0, 1]` 的 RGB。

- [手部查询](../dexmani_policy/models/obs/fusion/hand_query.py)使用基座坐标系下的点云、腕部位姿 `eef_pose`（位置和 6D 旋转）与指尖位置。`fingertip_xyz` 和归一化的局部触觉力 `finger_tactile_force` 均为 `[5, 3]`，手指顺序须一致。
- [RGB 与点云融合](../dexmani_policy/models/obs/fusion/rgb_point.py)需要同一时刻的点云、`uint8 [H, W, 3]` 图像和标定参数。3×3 内参对应原图，3×4 外参将点云坐标变换到 OpenCV 相机坐标系，两者均按行展开。

## 观测与动作的时间对齐

**`obs[t]` 是执行 `action[t]` 前的观测。** 各字段沿时间拼接到 `data/<字段名>`。`meta/episode_ends` 记录累计帧数，例如 `[100, 180]` 表示两个回合 `[0, 100)` 和 `[100, 180)`。

[采样窗口](../dexmani_policy/datasets/windows.py)内，观测和动作标签从同一时刻开始，最后一帧观测对应第一步待执行动作。因此 `future_steps = horizon - n_obs_steps + 1`。

| 默认配方 | 观测帧数 `n_obs_steps` | 标签长度 `horizon` | 返回步数 `future_steps` | 每次执行 `n_action_steps` |
| --- | ---: | ---: | ---: | ---: |
| Hand Query 等 10 个策略 | 2 | 16 | 15 | 8 |
| CordViP | 3 | 16 | 14 | 8 |
| HanToken | 2 | 33 | 32 | 16 |

以 Hand Query 为例，观测覆盖 `t−1` 和 `t`，标签覆盖 `t−1` 至 `t+14`。推理返回 `t` 至 `t+14` 的动作，执行到 `t+7` 后重新规划。

跨环境比较时，**重规划间隔为 `n_action_steps × dt`**。同样执行 8 步，在 `pour` 中约为 0.5 秒，在 `water_plant` 中为 0.16 秒。

窗口只在一个回合内采样，缺帧时复制首帧或末帧。常规配方最多在末尾补 `n_action_steps - 1` 帧。HanToken 覆盖每个真实时刻，损失只计入有效的未来动作。

### 训练前检查

```python
from dexmani_policy.train import build_dataset, load_config

cfg = load_config("hand_query", ["task_name=pour", "dataset.max_train_episodes=1"])
sample = build_dataset(cfg)[1]
print({key: tuple(value.shape) for key, value in sample["obs"].items()})
print(tuple(sample["action"].shape))
```

第二个窗口读取前两帧的 XYZ 点云，形状为 `[2, 1024, 3]`。动作标签为 `[16, 19]`，第一行对应历史动作，第二行才是当前要执行的动作。

## 留出集与示教预算

[数据集](../dexmani_policy/datasets/episodes.py)先划分示教，再采样窗口。`dataset.seed` 控制划分，`dataset.max_train_episodes` 限制训练示教数。`dexmani.real.canonical` 真机数据按 `source_episodes` 分组，同一条示教的片段始终在同一集合。归一化参数只用训练集原始帧拟合，每帧计一次。

主策略默认 `dataset.val_episodes=0`。设为正数可留出示教，供训练后单独分析，训练过程不会自动选模。

- 计算**离线动作误差**时，在能访问原始示教的环境中[加载策略](../README.md#部署与扩展)，用 `build_dataset(policy.config, validation=True)` 恢复留出集。从索引 `n_obs_steps - 1` 开始截取标签和 `action_valid`，对齐预测并排除补帧。
- 统计**任务成功率**时，运行[闭环评测](../README.md#闭环评测与回放)，由模拟器逐回合判定。

[两阶段训练](../README.md#两阶段训练)按示教来源去重计数。默认要求预训练拟合和选模使用的示教都属于主策略训练集。

| 场景 | 示教使用规则 |
| --- | --- |
| XHand 手姿码本 | 固定两阶段的 `dataset.seed`。`pretrain/vqvae_xhand` 设 `dataset.max_train_episodes=90`，保留默认的 `dataset.val_episodes=10`。打乱后前 90 条用于拟合，接下来 10 条用于选模。`dqrise` 用前 100 条训练，两阶段合计 100 条 |
| 时序 VAE | 两阶段使用相同的训练示教和时间窗口。VAE 重建 `action_rotvec`，条件 VAE 额外读取 `point_cloud` 和 `proprio` |
| 迁移实验 | DQ-RISE 或 CordViP 使用额外示教时，在主策略命令中加 `+initialization.allow_extra_demos=true`。同一任务的主策略留出集始终隔离。总预算为 `train_demos + extra_demos` |

## 视觉权重

DP 默认使用 `vision=resnet18`，从头训练。RGB 与点云融合需要图像块特征，可选下表两种[视觉预设](../dexmani_policy/configs/vision.py)，默认冻结 DINOv2-Small。

| 训练参数 | [下载命令](../scripts/download_pretrained.sh) | 默认权重目录 |
| --- | --- | --- |
| [`vision=dinov2`](https://huggingface.co/facebook/dinov2-small) | `./scripts/download_pretrained.sh dinov2` | `data/pretrained/dinov2-small` |
| [`vision=dinov3`](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `./scripts/download_pretrained.sh dinov3` | `data/pretrained/dinov3-small` |

已有匹配的本地权重时，可在训练命令中用 `initialization.rgb` 指向对应目录。

## CordViP 接触标签

仅预训练 CordViP 编码器并使用接触监督时需要标签。[标注程序](../dexmani_policy/datasets/preprocess/contact_map.py)根据物体表面法向和手部点云计算每个物体点的接触分数 `contact_map`。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

`pretrain/cordvip` 读取生成的 `robot_data/dexmani_sim/cordvip/pour.zarr`。主策略 `cordvip` 读取原始 `robot_data/dexmani_sim/pour.zarr`，训练和推理都无需接触标签。
