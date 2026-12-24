# DexMani Policy

DexMani Policy 从示教中学习机械臂与灵巧手的协同操作。项目为 [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) 和 [DexJoCo](https://github.com/haoyangzhanglab/dexjoco) 提供统一的离线训练与闭环评测流程，便于比较**观测编码、动作表示和轨迹生成方法**。

[整体架构](#整体架构) · [策略配方](#策略配方) · [安装与数据准备](#安装与数据准备) · [本地训练](#本地训练) · [SSH 远程训练](SSH服务器训练部署.md) · [闭环评测与回放](#闭环评测与回放) · [消融实验](#消融实验与结果汇总) · [策略部署](#策略部署)

## 整体架构

[训练入口](dexmani_policy/train.py)按 Hydra 配方组装数据集和策略。离线训练时，策略以观测历史为条件，从示教动作中学习。闭环执行时，控制器只执行预测序列的前几步，再根据新观测重新规划。

```mermaid
flowchart LR
    D["Zarr 示教"] -->|观测历史| E["观测编码器"]
    E -->|条件特征| A["动作模型"]
    D -->|动作监督| L["训练损失"]
    A -->|训练预测| L
    A -->|推理解码| P["物理动作序列"]
    P -->|执行前几步| R["模拟器或机器人"]
    R -->|更新观测历史| E
```

| 核心模块 | 职责 |
| --- | --- |
| [数据集](dexmani_policy/datasets) | 按示教来源划分数据，在回合内对齐观测和动作，只用训练数据拟合归一化参数 |
| [观测编码器](dexmani_policy/models/obs) | 从 RGB、点云等视觉观测中提取特征，与本体状态一起作为动作模型的输入 |
| [动作模型](dexmani_policy/models/action) | 通过扩散、流匹配或直接回归预测动作序列，支持手姿码本和时序潜变量等表示 |
| [策略](dexmani_policy/policies) | 组合编码器与动作模型，定义训练目标，负责物理动作与模型表示之间的转换 |
| [训练](dexmani_policy/training) | 按需加载[预训练权重](dexmani_policy/training/pretrain)，优化策略参数，保存模型、配置和续训状态 |
| [部署](dexmani_policy/deployment.py)与[评测](dexmani_policy/evaluation) | 从断点恢复策略，输出物理动作。评测时由[环境适配器](dexmani_policy/evaluation/runners)与模拟器交互并记录回合 |

### 观测与动作如何对齐

`obs[t]` 是执行 `action[t]` **之前**的观测。以 DP3 的默认配置为例，16 步训练窗口包含 1 步历史动作，因此从当前时刻起可预测 15 步。

| 环节 | 时间范围 | 含义 |
| --- | --- | --- |
| 观测输入 | `t−1` 到 `t` | `n_obs_steps=2`，输入最近两帧 |
| 动作监督 | `t−1` 到 `t+14` | `horizon=16`，与观测窗口同时开始 |
| 策略输出 | `t` 到 `t+14` | 从当前时刻开始，长度为 `horizon - n_obs_steps + 1` |
| 实际执行 | `t` 到 `t+7` | `n_action_steps=8`，在 `t+8` 重新规划 |

## 策略配方

所有主策略都使用本体状态。用 `--config-name` 选择[配方](dexmani_policy/configs)。标为“两者”的配方默认使用 DexManiSim，添加 `eval=dexjoco` 会同时切换示教路径、本体状态、动作标签和评测环境。

| 配方 | 环境 | 视觉输入与特征 | 动作生成方法 |
| --- | --- | --- | --- |
| [`dp`](dexmani_policy/configs/dp.yaml) | 两者 | RGB，默认从头训练 ResNet-18 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 用条件扩散生成动作序列 |
| [`dp3`](dexmani_policy/configs/dp3.yaml) | 两者 | XYZ 点云全局特征 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 用点云和本体状态引导动作扩散 |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) | DexManiSim | 手部与物体点云的交互特征 | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 用手物交互和臂手协同特征引导动作扩散 |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 两者 | XYZRGB 逐点特征 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 联合训练流匹配和一致性目标 |
| [`maniflow_v7`](dexmani_policy/configs/maniflow_v7.yaml) | 两者 | RGB，融合冻结的 DINOv3 ViT-S/16 第 7、9、11 层，每帧使用 64 个视觉查询和 1 个本体状态 token | 沿用 ManiFlow 的 DiT-X、流匹配和 EMA 一致性目标 |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 两者 | 语义点云 | DiT-X 在连续动作空间做[流匹配](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/configs/sat.yaml) | 两者 | 语义点云 | [SAT](https://github.com/XiaohanLei/SAT) 将每个动作维度的整段轨迹编码为一个 token |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 两者 | 语义点云 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 联合生成手臂轨迹和手姿在有序码本中的位置 |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | 语义点云 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) 用时序 VAE 压缩动作片段，在潜空间做流匹配 |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) | DexJoCo | 语义点云 | [HanToken](https://aus.bot/research/hantoken/) 分别编码腕部和手指状态，一次前向预测整段动作 |

- **比较观测编码**　`dp` 和 `dp3` 共享[扩散模型配置](dexmani_policy/configs/common/diffusion.yaml)，分别使用 RGB 和点云。若只改变点云编码器，可做 [DP3 消融实验](#消融实验与结果汇总)。
- **比较动作表示**　在 DexJoCo 上，`flowmatch`、`dqrise` 和 `cola_flow` 共享[语义点云编码器](dexmani_policy/models/obs/fusion/semantic_point.py)和 [DiT-X 主干配置](dexmani_policy/configs/common/dit_flow.yaml)，可用于比较连续动作、手姿码本和时序潜变量。

## 安装与数据准备

以下命令在本仓库根目录执行。离线训练无需安装模拟器。推荐 Python 3.10，先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再安装项目依赖。最远点采样和近邻分组还需要匹配的 PyTorch3D。

```bash
python -m pip install -r requirements.txt -e .
```

按下表链接导出 Zarr v2 示教，每个任务一个目录。用 `task_name` 指定任务，`zarr_path` 可覆盖默认路径。下表以单臂任务为例。

| 示教来源与导出方法 | 数据路径示例 | 本体状态 | 默认动作标签 |
| --- | --- | --- | --- |
| [DexManiSim · xArm7 + XHand](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/data_process/hdf5_to_zarr.py) | `robot_data/dexmani_sim/pour.zarr` | `joint_state`，19 维 | `action`，19 维关节目标 |
| [DexJoCo · Panda + Allegro](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/water_plant.zarr` | `proprio`，23 维 | `action_rotvec`，22 维末端位姿与手指目标 |

DexManiSim 上的 `dp`、`dp3`、`maniflow` 和 `maniflow_v7` 还支持 `action_key=action_ee`，用末端位置、6D 旋转和手指关节目标表示动作。

**语义点云**将每个局部点云的中心投影到同步的 RGB 图像，融合对应位置的 DINO 特征与局部几何特征。`camera_intrinsic` 对应 RGB 原图，`camera_extrinsic` 将点云坐标变换到 OpenCV 相机坐标系。编码器默认冻结 [DINOv3](data/README.md)，首次训练前运行 `./scripts/download_pretrained.sh dinov3` 下载权重。

## 本地训练

### 单阶段训练

用 `hydra.run.dir` 为每次训练指定独立的实验目录 `RUN`。只查看配置时，在单次训练命令末尾加 `--cfg job --resolve`。

**DexManiSim · DP3**　从 Pour 任务中选取最多 100 条示教，无需下载视觉权重。

```bash
RUN=experiments/dp3/pour/run01
python -m dexmani_policy.train --config-name=dp3 task_name=pour \
  dataset.max_train_episodes=100 hydra.run.dir="$RUN"
```

**DexManiSim · ManiFlow v7**　仅需 RGB 和本体状态。先准备 [DINOv3 权重](data/README.md)。图像默认等比缩放并补边至 224×224，可用 `'policy.encoder.rgb.image_size=[240,320]'` 指定高、宽，两者都须为 16 的倍数。

```bash
RUN=experiments/maniflow_v7/pick_apple_messy/run01
python -m dexmani_policy.train \
  --config-name=maniflow_v7 \
  task_name=pick_apple_messy \
  hydra.run.dir="$RUN"
```

**DexJoCo · FlowMatch**　使用 Water Plant 任务的语义点云和本体状态。

```bash
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch eval=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

[主策略](dexmani_policy/configs/common/train.yaml)默认训练 50,000 步，每步使用 128 个观测窗口。学习率先线性预热再余弦衰减，预热步数须小于计划总步数。

**续训**　主策略、时序 VAE 和 CordViP 观测编码器训练中断后，用 `python -m dexmani_policy.resume --run "$RUN"` 从 `checkpoints/latest.pt` 继续训练。

### 两阶段训练

DQ-RISE 先学习手姿码本，[CoLA-Flow](SSH服务器训练部署.md#语义点云与两阶段训练) 先学习动作片段的潜变量，CordViP 可选用预训练的观测编码器。两个阶段都使用 `dexmani_policy.train`。下表中的 `PRE` 是第一阶段训练完成后的输出目录。

| 主策略 | 第一阶段配方 | 第二阶段加载参数 |
| --- | --- | --- |
| DQ-RISE · XHand | [`pretrain/vqvae`](dexmani_policy/configs/pretrain/vqvae.yaml) 或 [`pretrain/vqvae_xhand`](dexmani_policy/configs/pretrain/vqvae_xhand.yaml) | `initialization.codebook="$PRE/codebook.npz"` |
| DQ-RISE · Allegro | [`pretrain/vqvae_allegro`](dexmani_policy/configs/pretrain/vqvae_allegro.yaml) | `eval=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| CoLA-Flow | [`pretrain/temporal_vae`](dexmani_policy/configs/pretrain/temporal_vae.yaml) | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| CordViP | [`pretrain/cordvip`](dexmani_policy/configs/pretrain/cordvip.yaml) | `initialization.encoder="$PRE/encoder.pt"` |

**两个阶段须使用相同的任务、示教划分和策略窗口。** 数据集先按来源留出 `dataset.val_episodes` 条示教（默认 0 条），再过滤过短的片段并按预算取样。留出集不参与训练或选模。DexJoCo 两阶段还须使用相同的随机化分组。

**DQ-RISE · XHand**　以下 Bash 示例把示教预算设为 100 条。选满 100 条时，第一阶段用前 90 条拟合码本，用后 10 条按关节角平均绝对误差选模。第二阶段使用全部 100 条。

```bash
PRE=experiments/pretrain/vqvae_xhand/pour/run01
RUN=experiments/dqrise/pour/run01
shared=(task_name=pour dataset.seed=42 dataset.max_train_episodes=100)

python -m dexmani_policy.train --config-name=pretrain/vqvae_xhand \
  "${shared[@]}" hydra.run.dir="$PRE" &&
python -m dexmani_policy.train --config-name=dqrise \
  "${shared[@]}" initialization.codebook="$PRE/codebook.npz" hydra.run.dir="$RUN"
```

**CordViP 接触监督**需要逐点接触标签。以下命令从原始示教生成 `robot_data/dexmani_sim/cordvip/pour.zarr`，供第一阶段使用。主策略仍读取原始示教。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

关闭接触监督时，设 `model.contact_loss_weight=0` 并用 `zarr_path` 指向原始示教。使用真机数据时，两个阶段需对应相同的原始录制片段和物体位姿标注。

## 闭环评测与回放

将 `RUN` 设为本地训练或[从服务器取回](SSH服务器训练部署.md#从上传到取回)的主策略目录。[评测器](dexmani_policy/evaluate.py)加载最新断点，优先使用 EMA 权重。默认用种子 `0 1 2` 各运行 50 回合，逐回合结果和成功率写入 `$RUN/eval/<评测目录>/result_details.json`。

以下假设模拟器仓库与本项目同级，安装命令只需运行一次。`--action-steps 8` 表示每执行 8 步重新规划。省略时沿用训练配方，例如 DP3 为 8 步，HanToken 为 16 步。

**DexManiSim** 需要支持 CUDA 和 Vulkan 的 NVIDIA GPU。评测从场景池中无放回抽样，若与训练或留出场景重叠则报错。

```bash
python -m pip install -e ../dexmani_sim
RUN=experiments/dp3/pour/run01
python -m dexmani_policy.evaluate "$RUN" --action-steps 8
```

**DexJoCo** 在 `rand_obj` 设置下随机化物体布局。将两个项目安装在 Conda 环境 `policy` 中，通过 `run_policy.sh` 启动评测和回放。

```bash
conda activate policy
python -m pip install -e '../dexjoco/dexjoco[policy]'
RUN=experiments/flowmatch/water_plant/run01
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" --action-steps 8
```

**回放**　评测时加 `--save-replay` 保存初始场景和实际执行的动作。[回放程序](dexmani_policy/replay_eval.py)据此重现指定回合，导出 RGB、深度和点云。只需录像时，评测命令加 `--video` 即可。

```bash
RUN=experiments/dp3/pour/run01
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

## 消融实验与结果汇总

主表实验固定 `dataset.seed=42`，每个任务选取 100 条示教，用 `training.seed=0,1,2` 独立训练三次。每次训练 50,000 步，批量为 128，另行记录每个窗口的动作重复次数。评测最终断点时，各策略使用相同的场景、评测种子和回合数，统一每 8 步重规划。

以下比较 DP3 的两种[点云编码器](dexmani_policy/models/obs/fusion/point_state.py)，共训练 6 个模型。

```bash
ROOT=experiments/pour_encoder/run01
python -m dexmani_policy.train -m --config-name=dp3 task_name=pour \
  dataset.max_train_episodes=100 dataset.seed=42 training.seed=0,1,2 \
  policy.encoder.encoder_type=dp3,idp3 hydra.sweep.dir="$ROOT"

for run in "$ROOT"/[0-9]*; do
    python -m dexmani_policy.evaluate "$run" --action-steps 8 --output-dir "$run/eval/paper"
done
./scripts/summarize.sh "$ROOT" --eval paper --by policy.encoder.encoder_type > "$ROOT/results.csv"
```

[汇总程序](dexmani_policy/evaluation/summarize.py)先对每个模型在各评测种子下的成功率取平均，再计算跨训练种子的平均成功率 `success_pct`（%）和样本标准差 `train_std_pp`（百分点）。

两阶段消融应固定第一阶段权重。汇总程序会拒绝合并使用不同码本、时序 VAE 或 CordViP 编码器权重的结果。若要比较这些版本，可用 `--by pretraining_sha256` 分组。

## 策略部署

自定义控制循环和闭环评测共用 [`load_policy`](dexmani_policy/deployment.py)。策略只需加载一次，每个回合开始时重置策略并清空观测历史。

```python
from dexmani_policy.deployment import load_policy

policy = load_policy("experiments/dp3/pour/run01")
info = policy.info
policy.reset_episode(seed=0)
```

1. 按 `info.observation_fields` 组织 `history`，每个字段按时间顺序堆叠最近 `info.n_obs_steps` 帧。历史不足时复制首帧。
2. 调用 `policy.predict(history)`，得到形状为 `[future_steps, control_action_dim]` 的物理动作序列。
3. 以 `info.control_dt_s` 秒为控制周期，执行前 `info.n_action_steps` 步，更新观测并重新规划。

**真机执行前须核对动作模式、坐标系、单位、关节顺序和控制周期。** 使用语义点云时还须确认 RGB 原图分辨率与训练一致，标定与当前相机匹配。
