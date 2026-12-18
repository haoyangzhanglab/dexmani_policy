# DexMani Policy

DexMani Policy 用仿真或真机示教学习单臂与灵巧手的协同操作。项目提供统一的训练、部署和闭环评测流程，方便在 [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) 和 [DexJoCo](https://github.com/haoyangzhanglab/dexjoco) 上比较观测编码、动作表示和生成方法。

[整体架构](#整体架构) · [策略配方](#策略配方) · [安装与数据准备](#安装与数据准备) · [本地训练](#本地训练) · [远程训练](SSH服务器训练部署.md) · [闭环评测](#闭环评测与回放) · [消融实验](#批量消融与结果汇总) · [部署](#部署与扩展)

## 整体架构

策略根据最近几帧观测预测一段动作。控制器执行前几步，再用新观测重新规划。训练与部署共用同一套观测编码和动作表示。

```mermaid
flowchart LR
    D["示教回合"] --> W["回合内采样窗口"]
    W -->|观测历史| E["观测编码器"]
    E -->|条件特征| A["动作模型"]
    W -->|动作与辅助标签| L["训练损失"]
    A -->|训练预测| L
    A -->|推理解码| P["物理动作序列"]
    P -->|执行前几步| R["模拟器或机器人"]
    R -->|更新观测历史| E
```

- [数据集](dexmani_policy/datasets)先按示教来源划分训练集和留出集，再在回合内对齐观测与动作。归一化参数只用训练集拟合。
- [策略](dexmani_policy/policies)组合[观测编码器](dexmani_policy/models/obs)与[动作模型](dexmani_policy/models/action)，定义训练目标和动作解码方式。[配置](dexmani_policy/configs)决定每次实验使用的输入、模型和训练参数。
- [训练模块](dexmani_policy/training)保存模型、归一化参数和实验配置。[闭环评测](dexmani_policy/evaluation)与自定义控制循环通过同一[部署接口](dexmani_policy/deployment.py)加载策略。

**时间对齐**　`obs[t]` 是执行 `action[t]` 前的观测。以 Hand Query 为例，策略看到 `t−1` 和 `t` 两帧，训练标签覆盖 `t−1` 至 `t+14`。推理从 `t` 开始返回 15 步动作，默认执行 8 步，在 `t+8` 重新规划。各配方的执行步数以 `policy.info.n_action_steps` 为准。

## 策略配方

用 `--config-name` 选择配方。表中标为“两者”的配方默认使用 DexManiSim，加 `eval=dexjoco` 切换到 DexJoCo。

### 手部交互、图像与点云

| 配方 | 环境 | 观测与核心方法 |
| --- | --- | --- |
| [`hand_query`](dexmani_policy/configs/hand_query.yaml) | DexManiSim | [Hand Query](dexmani_policy/models/obs/fusion/hand_query.py) 用腕部和五个指尖查询局部点云，触觉力调制指尖特征，通过流匹配生成关节动作 |
| [`sar_hq`](dexmani_policy/configs/sar_hq.yaml) | DexManiSim | 在 Hand Query 基础上，让动作 token 在指定层再次查询场景 |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) | DexManiSim | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 用手部点云、物体点云和关节状态编码交互，引导动作扩散 |
| [`dp`](dexmani_policy/configs/dp.yaml) | 两者 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 用 RGB 和本体状态引导动作扩散，默认从头训练 ResNet18 |
| [`dp3`](dexmani_policy/configs/dp3.yaml) | 两者 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 用 XYZ 点云的全局特征和本体状态引导动作扩散 |
| [`fdp3`](dexmani_policy/configs/fdp3.yaml) | 两者 | [3D FDP](https://arxiv.org/abs/2509.18676) 根据 XYZ 点云和本体状态预测场景运动，再用预测流引导动作扩散。训练前需[生成场景流标签](#3d-fdp-场景流标签) |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 两者 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 保留 XYZRGB 逐点特征，结合本体状态联合学习流匹配与一致性目标 |

### 语义点云与动作表示

以下配方共用[语义点云编码器](dexmani_policy/models/obs/fusion/semantic_point.py)，观测字段、归一化与编码器参数集中在[共享配置](dexmani_policy/configs/common/semantic_point.yaml)。编码器将点云局部区域的中心投影到 RGB 图像，融合对应的 DINO 特征与局部几何特征。比较动作表示时，可固定视觉骨干和示教划分，以 `flowmatch` 为基线。

| 配方 | 环境 | 动作表示与生成 |
| --- | --- | --- |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 两者 | 用 DiT-X 在连续动作空间做[流匹配](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/configs/sat.yaml) | 两者 | [SAT](https://github.com/XiaohanLei/SAT) 将每个动作维度的整段轨迹编码为一个 token |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) | DexJoCo | [HanToken](https://aus.bot/research/hantoken/) 分别编码腕部和手指状态，一次前向预测整段动作 |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 两者 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 联合生成手臂轨迹和手姿在有序码本中的位置 |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | [CoLA-Flow](https://arxiv.org/abs/2601.23087) 用时序 VAE 压缩动作片段，在潜空间做流匹配 |
| [`ldp_flow`](dexmani_policy/configs/ldp_flow.yaml) | DexJoCo | [LDP](https://arxiv.org/abs/2606.08657) 用点云与本体状态作为时序 VAE 的条件，在潜空间做流匹配 |

## 安装与数据准备

以下命令均在仓库根目录执行。推荐 Python 3.10。先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再安装项目依赖。使用最远点采样或近邻分组的策略还需安装匹配的 PyTorch3D。离线训练无需安装模拟器。

```bash
python -m pip install -r requirements.txt -e .
```

| 目录 | 用途 |
| --- | --- |
| `robot_data/` | 按环境、任务组织的 Zarr v2 示教及离线标签 |
| [`data/pretrained/`](data/README.md) | 第三方模型权重。语义点云策略默认使用冻结的 DINOv3-S/16 |
| `experiments/` | 本项目的训练断点、码本、编码器、指标与评测结果 |

按下表链接导出示教，每项任务对应一个 Zarr 目录。用 `task_name` 选择任务，数据放在其他位置时用 `zarr_path` 指定路径。

| 环境与示教导出 | 示例路径 | 本体状态 | 默认动作 |
| --- | --- | --- | --- |
| [DexManiSim · xArm7 + XHand](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/data_process/hdf5_to_zarr.py) | `robot_data/dexmani_sim/pour.zarr` | `joint_state`，19 维 | `action`，19 维关节目标 |
| [DexJoCo · Panda + Allegro](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/water_plant.zarr` | `proprio`，23 维 | `action_rotvec`，22 维末端位姿与手指目标 |

- Hand Query 和 SAR-HQ 使用 `point_cloud`、`eef_pose`、`fingertip_xyz` 和 `finger_tactile_force`。点云与手部位置使用同一基座坐标系。关闭触觉用 `policy.encoder.use_tactile=false`。
- 语义点云策略需要同步的 `point_cloud`、`rgb` 和相机标定。`camera_intrinsic` 对应 RGB 原图，`camera_extrinsic` 将点云坐标变换到 OpenCV 相机坐标系。
- DexManiSim 的 `dp`、`dp3`、`fdp3` 和 `maniflow` 也支持 `action_key=action_ee`，使用末端位置、6D 旋转和手指关节目标。

## 本地训练

每次实验使用独立的 `RUN` 目录，续训、评测和部署沿用该目录。主策略默认训练 50,000 步。只查看配置时，在单次训练命令末尾加 `--cfg job --resolve`。使用服务器时见 [SSH 远程训练](SSH服务器训练部署.md)。

**DexManiSim · Hand Query**　使用 Pour 任务的最多 100 条示教。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 hydra.run.dir="$RUN"
```

**DexJoCo · FlowMatch**　首次使用时下载[视觉权重](data/README.md)。

```bash
./scripts/download_pretrained.sh
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch eval=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 3D FDP 场景流标签

[离线标注](dexmani_policy/datasets/preprocess/scene_flow.py)用 [CoTracker3](https://github.com/facebookresearch/co-tracker) 跟踪首帧查询点，结合对齐的 RGB、深度图（`uint16`，毫米）和相机标定计算相邻帧的 3D 位移。首次标注时通过 Torch Hub 获取跟踪器。[策略](dexmani_policy/policies/fdp3.py)在推理时自行预测场景流，只需 XYZ 点云和本体状态。

以下示例先标注全部回合，再打包为独立的训练 Zarr。已有对应训练包时，设置 `DATA` 后直接训练。标注、打包和训练应使用相同的点云字段与 `policy.num_queries`（默认 100）。

```bash
DATA=robot_data/dexmani_sim/fdp3/pour_consistent.zarr
python -m dexmani_policy.datasets.preprocess.scene_flow task_name=pour
python -m dexmani_policy.datasets.preprocess.scene_flow task_name=pour --pack --output "$DATA"
```

Pour 示例使用 100 条示教训练，另留出 50 条做离线验证。默认每 12 步重新规划，训练窗口沿用 DP3 的设置。

```bash
RUN=experiments/fdp3/pour/run01
python -m dexmani_policy.train --config-name=fdp3 task_name=pour zarr_path="$DATA" \
  dataset.seed=42 dataset.max_train_episodes=100 dataset.val_episodes=50 \
  training.seed=42 training.total_steps=50000 hydra.run.dir="$RUN"
```

本地也可省略打包步骤和训练命令中的 `zarr_path`，直接读取原始示教旁的标签。修改 RGB-D 或标定后，用 `--force` 重新标注，若需打包请另存到新目录。

### 两阶段训练

`dqrise`、`cola_flow` 和 `ldp_flow` 先学习动作表示，`cordvip` 可选用预训练观测编码器。两个阶段都使用 [`dexmani_policy.train`](dexmani_policy/train.py)，各自指定输出目录。下表用 `PRE` 表示第一阶段目录。

| 主策略 | 第一阶段 `--config-name` | 主策略加载参数 |
| --- | --- | --- |
| `dqrise` · XHand | `pretrain/vqvae` 或 `pretrain/vqvae_xhand` | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro | `pretrain/vqvae_allegro` | `eval=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | `pretrain/temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `ldp_flow` | `pretrain/conditional_temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip` | `pretrain/cordvip` | `initialization.encoder="$PRE/encoder.pt"` |

第一阶段拟合与选模用到的示教都计入实验预算，默认须来自主策略的训练集。时序 VAE 与主策略还需使用相同的训练窗口。完整示例见 [CoLA-Flow 远程训练](SSH服务器训练部署.md#两阶段训练)。

预训练 CordViP 编码器时，先为物体点云[生成接触标签](dexmani_policy/datasets/preprocess/contact_map.py)。第一阶段读取 `robot_data/dexmani_sim/cordvip/pour.zarr`，主策略读取原始示教。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

### 断点续训

训练中断后，使用原来的 `RUN` 和示教，从 `checkpoints/latest.pt` 恢复模型、优化器与训练进度。数据迁移后可加 `--zarr-path` 指定新位置。3D FDP 续训还需保持训练回合的场景流标签一致。

```bash
python -m dexmani_policy.resume --run "$RUN"
```

## 闭环评测与回放

将 `RUN` 设为本地训练或[从服务器取回](SSH服务器训练部署.md#查看进度续训与取回结果)的主策略目录。[评测器](dexmani_policy/evaluate.py)默认加载最新断点，训练启用 EMA 时使用 EMA 权重。以下假设模拟器仓库与本项目同级，安装命令只需执行一次。

**DexManiSim**　需要支持 CUDA 和 Vulkan 的 NVIDIA GPU。评测从场景池中无放回抽样。若抽中的场景与训练集、留出集或同任务预训练场景重叠，评测会报错。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo**　使用 `rand_obj`，每回合随机化物体布局。将两个项目安装在 Conda 环境 `policy` 中，评测和回放均通过 `run_policy.sh` 启动。

```bash
conda activate policy
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

默认使用评测种子 `0 1 2`，每个种子 50 回合，共 150 回合。成功率与逐回合结果写入 `$RUN/eval/<评测目录>/result_details.json`。可用 `--action-steps` 调整每次执行的动作步数。

保存视频用 `--video`。若需事后导出 RGB、深度和点云，用 `--save-replay` 记录初始条件与实际执行的动作。下面在 DexManiSim 中评测并[回放](dexmani_policy/replay_eval.py)一个回合。

```bash
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

## 批量消融与结果汇总

固定 `dataset.seed`、训练示教数与留出数量，改变 `training.seed` 做独立重复。各组使用相同的评测种子、回合数和重规划间隔。以下比较 Hand Query 开启与关闭触觉的表现，每组训练三个模型。

```bash
ROOT=experiments/pour_tactile/run01
python -m dexmani_policy.train -m --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 dataset.seed=42 training.seed=0,1,2 \
  policy.encoder.use_tactile=true,false hydra.sweep.dir="$ROOT"

for run in "$ROOT"/[0-9]*; do
    python -m dexmani_policy.evaluate "$run" --output-dir "$run/eval/paper"
done
./scripts/summarize.sh "$ROOT" --eval paper --by policy.encoder.use_tactile > "$ROOT/results.csv"
```

[汇总程序](dexmani_policy/evaluation/summarize.py)先计算每个模型的成功率，再按触觉开关分组。`success_pct` 是跨训练种子的平均成功率（%），`train_std_pp` 是跨训练种子的样本标准差（百分点）。

## 部署与扩展

从 [`dexmani_policy.deployment`](dexmani_policy/deployment.py) 导入 `load_policy`，用 `policy = load_policy(run_dir)` 加载主策略。每回合开始时清空观测历史，调用 `policy.reset_episode(seed=episode_seed)`，然后循环执行以下步骤。

1. 按 `policy.info.observation_fields` 收集观测，按时间顺序堆叠最近 `policy.info.n_obs_steps` 帧。历史不足时复制首帧。
2. 调用 `policy.predict(history)`，得到形状为 `[future_steps, control_action_dim]` 的物理动作序列。
3. 执行前 `policy.info.n_action_steps` 步，更新观测并重新规划。

3D FDP 在每回合首次预测时选取锚点并持续复用。离线用 `policy.predict_batch(batch["obs"])` 预测独立窗口时，每条样本需提供该回合的首帧 `query_points`。

**真机执行前须核对动作模式、坐标系、单位、关节顺序和控制周期。** 使用语义点云时还须确认原图分辨率与训练一致，标定与当前相机匹配。

新增方法可参考 [SAR-HQ 配方](dexmani_policy/configs/sar_hq.yaml)与[策略实现](dexmani_policy/policies/sar_hq.py)，复用已有的数据加载、模型构建和训练流程。
