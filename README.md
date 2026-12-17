# DexMani Policy

DexMani Policy 从仿真或真机示教中学习机械臂与灵巧手的协同操作。仓库提供 **12 个策略配方**，支持在 DexManiSim 和 DexJoCo 中闭环评测，便于比较观测编码、动作表示和动作生成方法。

[整体架构](#整体架构) · [选择策略](#策略配方) · [准备数据](data/README.md) · [本地训练](#安装与数据准备) · [远程训练](SSH服务器训练部署.md) · [两阶段训练](#两阶段训练) · [评测与回放](#闭环评测与回放) · [消融实验](#批量消融与结果汇总)

## 整体架构

策略由**观测编码器**和**动作模型**组成。离线训练时，编码器从最近几帧观测提取条件特征，动作模型学习在该条件下生成示教动作。闭环执行时，机器人只执行预测序列的前几步，策略再根据新观测重新规划。

```mermaid
flowchart LR
    subgraph train["离线训练"]
        direction TB
        D["示教窗口"] -->|观测历史| E["观测编码器"]
        E -->|条件特征| M["动作模型"]
        D -->|动作标签| L["训练损失"]
        M -->|预测值| L
    end
    subgraph rollout["闭环执行"]
        direction TB
        P["策略推理"] -->|执行前几步动作| R["模拟器或机器人"]
        R -->|更新观测历史| P
    end
    train -->|策略断点| rollout
```

| 核心模块 | 职责 |
| --- | --- |
| [数据集](dexmani_policy/datasets) | 按示教来源划分数据，在回合内对齐观测和动作，只用训练集拟合归一化参数 |
| [观测编码器](dexmani_policy/models/obs) | 将图像、点云、本体状态或触觉编码为全局特征或局部 token |
| [动作模型](dexmani_policy/models/action) | 在连续动作、手姿码本或潜空间中建模动作序列，支持直接回归、扩散和流匹配 |
| [策略](dexmani_policy/policies) | 组合观测编码器与动作模型，定义训练目标，将模型输出还原为物理动作 |
| [训练器](dexmani_policy/training/trainer.py) | 更新模型，保存包含配置、归一化参数、权重和续训状态的断点 |
| [部署接口](dexmani_policy/deployment.py)与[评测器](dexmani_policy/evaluation) | 从断点恢复策略，接收实时观测，执行动作并统计任务成功率 |

以 [Hand Query](dexmani_policy/policies/hand_query.py) 为例，[编码器](dexmani_policy/models/obs/fusion/hand_query.py)根据腕部位姿和五个指尖的位置构造查询，用触觉力调制对应的指尖查询，再从场景点云中提取特征。[DiT-X](dexmani_policy/models/action/backbones/ditx.py) 根据这些特征预测速度场，[流匹配解码器](dexmani_policy/models/action/denoising/flow.py)从噪声生成关节目标。按默认的[时间窗口](data/README.md#观测与动作的时间对齐)，策略输入 **2 帧观测**，返回 **15 步动作**，执行 **8 步**后重新规划。

## 策略配方

用 `--config-name` 选择配方。下表列出本仓库的单臂实现。标为“两者”的配方默认使用 DexManiSim，训练时加 `eval=dexjoco` 可切换到 DexJoCo。各配方所需的数据见[观测字段表](data/README.md#各配方的观测)。

| 配方 | 支持环境 | 主要方法 |
| --- | --- | --- |
| [`hand_query`](dexmani_policy/configs/hand_query.yaml) | DexManiSim | 用手部几何和触觉查询场景点云，以流匹配生成关节动作 |
| [`sar_hq`](dexmani_policy/configs/sar_hq.yaml) | DexManiSim | 在 Hand Query 基础上，让动作 token 在[指定网络层](dexmani_policy/models/action/backbones/dual_crossattn_ditx.py)再次查询场景 |
| [`dp`](dexmani_policy/configs/dp.yaml) | 两者 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 用 RGB 和本体状态引导条件 U-Net 去噪 |
| [`dp3`](dexmani_policy/configs/dp3.yaml) | 两者 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 用全局点云特征和本体状态引导扩散 |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) | DexManiSim | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 编码手部与物体的交互以及臂手协同关系，引导扩散 |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 两者 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 保留逐点特征，联合训练流匹配和一致性目标 |

### RGB 与点云融合

以下六个配方都用[语义点编码器](dexmani_policy/models/obs/fusion/semantic_point.py)将局部点云与图像特征对齐，通过轻量残差融合保留几何特征，再加入本体状态。研究动作表示时，可先用 `flowmatch` 建立连续动作基线。

默认 DINOv2 保留末层特征；使用 `vision=dinov3` 时，在一次视觉前向中平均归一化的中间层与末层 patch 特征，维度不变。支持 BF16 的 GPU 可使用 `training.use_bfloat16=true`；相机投影和双线性采样仍为 FP32。融合结构已变更，旧版融合编码器 checkpoint 不能直接严格加载到新版。

| 配方 | 支持环境 | 动作表示与生成 |
| --- | --- | --- |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 两者 | 用 DiT-X 在连续臂手动作空间做[流匹配](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/configs/sat.yaml) | 两者 | [SAT](https://github.com/XiaohanLei/SAT) 将每个动作维度的整段轨迹编码为一个 token，做流匹配 |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) | DexJoCo | [HanToken](https://aus.bot/research/hantoken/) 分别编码腕部和手指状态，一次前向回归整段动作 |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 两者 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 联合生成手臂动作和手姿在有序码本中的位置 |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | 参考 [CoLA-Flow](https://arxiv.org/abs/2601.23087)，先用时序 VAE 压缩动作片段，再在潜空间做流匹配 |
| [`ldp_flow`](dexmani_policy/configs/ldp_flow.yaml) | DexJoCo | 参考 [LDP](https://arxiv.org/abs/2606.08657)，用点云和本体状态作为时序 VAE 的条件，在潜空间做流匹配 |

`dqrise`、`cola_flow` 和 `ldp_flow` 需要[两阶段训练](#两阶段训练)。`cordvip` 可以直接训练，也可以载入预训练的观测编码器。

## 安装与数据准备

以下命令均在仓库根目录执行。建议使用 Python 3.10，先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1。

```bash
python -m pip install -r requirements.txt -e .
```

Hand Query、FlowMatch 等使用最远点采样或近邻分组的配方还需安装与 PyTorch 和 CUDA 匹配的 PyTorch3D。离线训练无需安装模拟器。

按[数据指南](data/README.md)准备示教和所需权重。使用服务器 GPU 时见 [SSH 远程训练指南](SSH服务器训练部署.md)。

## 训练

从下面两个示例中任选一个。[训练入口](dexmani_policy/train.py)用 `--config-name` 选择策略，`eval` 选择环境和动作空间，`task_name` 指定任务。闭环评测需在训练后[单独运行](#运行评测)。

每次新训练使用独立的实验目录 `RUN`。在训练命令末尾加 `--cfg job --resolve` 可预览配置，不启动训练。

### DexManiSim 上的 Hand Query

从 `robot_data/dexmani_sim/pour.zarr` 中选用最多 100 条示教，执行 50,000 次优化器更新。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 training.total_steps=50000 hydra.run.dir="$RUN"
```

### DexJoCo 上的 FlowMatch

准备 `robot_data/dexjoco/water_plant.zarr` 和[视觉权重](data/README.md#视觉权重)。默认冻结 DINOv2-Small，用它提取图像特征。

```bash
./scripts/download_pretrained.sh dinov2
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch eval=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 断点续训

主策略训练在 `$RUN` 下保存实际配置 `config.yaml`、指标 `metrics.jsonl` 和断点 `checkpoints/latest.pt`。续训会核对示教划分，恢复模型、优化器和随机状态，继续原来的学习率计划。

```bash
python -m dexmani_policy.resume --run "$RUN"
```

分段训练时，首次启动就用 `training.total_steps` 设好总预算。加 `+max_updates=5000` 可让首次训练在 5,000 步后保存并退出。续训时用 `--max-updates 5000` 限制本次追加的步数，省略该参数则跑完剩余预算。

## 两阶段训练

第一阶段用 [`pretrain/` 配方](dexmani_policy/configs/pretrain)学习动作表示或观测编码器，将结果保存在 `PRE`。第二阶段加载下表所列文件，在新的 `RUN` 目录训练主策略。两阶段用于拟合和选模的示教按来源去重，计入[示教预算](data/README.md#两阶段训练如何计算示教数)。

| 主策略 | 第一阶段 `--config-name` | 主策略加载参数 |
| --- | --- | --- |
| `dqrise` · XHand | `pretrain/vqvae` 或 `pretrain/vqvae_xhand` | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro | `pretrain/vqvae_allegro` | `eval=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | `pretrain/temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `ldp_flow` | `pretrain/conditional_temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip`（可选） | [生成接触标签](data/README.md#cordvip-接触标签)后运行 `pretrain/cordvip` | `initialization.encoder="$PRE/encoder.pt"` |

以 `cola_flow` 为例，两阶段使用相同的任务、训练示教和时间窗口。第二阶段冻结时序 VAE，将动作片段编码为后验均值，归一化后在潜空间中学习速度场。

```bash
PRE=experiments/pretrain/temporal_vae/water_plant/run01
python -m dexmani_policy.train --config-name=pretrain/temporal_vae \
  task_name=water_plant hydra.run.dir="$PRE"

./scripts/download_pretrained.sh dinov2
RUN=experiments/cola_flow/water_plant/run01
python -m dexmani_policy.train --config-name=cola_flow task_name=water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt" hydra.run.dir="$RUN"
```

## 闭环评测与回放

### 运行评测

将 `RUN` 设为本地训练或[从服务器取回](SSH服务器训练部署.md#取回结果并在本地评测)的主策略目录。[评测器](dexmani_policy/evaluation/evaluator.py)从最新断点恢复策略和环境设置。训练启用 EMA 时默认使用 EMA 权重。

下面假设模拟器仓库与本项目同级。按训练环境选择一组命令，安装只需执行一次。

**[DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim)** 需要支持 CUDA 和 Vulkan 的 NVIDIA GPU。评测从任务的场景池中无放回抽样。若抽中主策略的训练或留出场景，或同任务预训练用过的场景，评测会在仿真前停止并报告冲突。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**[DexJoCo](https://github.com/haoyangzhanglab/dexjoco)** 按 `rand_obj` 设置逐回合重置物体布局，关闭视觉和动力学随机化。评测和回放都通过 `run_policy.sh` 启动。该脚本激活 Conda 环境 `policy`，请将两个项目安装在这个环境中。

```bash
conda activate policy
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

默认使用评测种子 `0 1 2`，每个种子运行 50 回合，共 150 回合。评测设置、逐回合结果和成功率保存在 `$RUN/eval/<评测目录>/result_details.json`。

比较方法时固定评测种子、顺序和每组回合数。`--action-steps` 控制每次重规划前执行几步动作，`--inference-steps` 控制扩散或流匹配生成一段动作时迭代几次。

### 回放单个回合

评测时加 `--video` 可直接保存视频。若要事后导出 RGB、深度和点云，用 `--save-replay` 保存初始条件和执行过的动作。下面在 DexManiSim 上单独评测一个回合，再从记录回放。

```bash
RUN=experiments/hand_query/pour/run01
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

每次评测使用新的输出目录。回放结果写入 `$EVAL/exports/`，第 0 帧是初始观测，执行 `T` 步后共导出 `T+1` 帧视频。DexManiSim 使用 `action_ee` 控制时，评测结果还记录每回合的逆运动学失败次数 `ik_failures`，回放使用实际执行的关节目标。

## 批量消融与结果汇总

以 Hand Query 的触觉消融为例。固定 `dataset.seed` 让各组使用相同示教，用三个 `training.seed` 分别训练开启和关闭触觉的模型，共 6 次训练。每个模型在相同的 150 个场景上评测。

```bash
ROOT=experiments/pour_tactile/run01
python -m dexmani_policy.train -m --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 dataset.seed=42 training.seed=0,1,2 \
  training.total_steps=50000 policy.encoder.use_tactile=true,false \
  hydra.sweep.dir="$ROOT"

for run in "$ROOT"/[0-9]*; do
    python -m dexmani_policy.evaluate "$run" --output-dir "$run/eval/paper"
done
./scripts/summarize.sh "$ROOT" --eval paper --by policy.encoder.use_tactile > "$ROOT/results.csv"
```

[汇总程序](dexmani_policy/evaluation/summarize.py)按任务、策略和 `--by` 指定的变量分组。每组内训练种子必须互异，同一模拟器和任务下的评测场景及顺序必须一致。上例生成两行结果，分别对应开启和关闭触觉。

| 结果 | 统计对象 | 如何解读 |
| --- | --- | --- |
| `result_details.json` | 同一模型的不同评测种子 | `success_rate_mean` 和 `success_rate_std` 给出各组成功率的均值和样本标准差，`avg_steps` 是成功回合首次达到成功条件的平均步数 |
| `results.csv` | 同一配置的不同训练种子 | `success_pct` 是各模型成功率的等权平均值（%），`train_std_pp` 是模型间的样本标准差（百分点） |

### 比较动作生成方法

报告结果时注明示教预算、[补帧规则](data/README.md#观测与动作的时间对齐)、预测目标、采样器、推理步数和每次执行的动作步数。

- 本仓库的 `dp` 默认预测干净动作，用 10 步 DDIM 采样。要采用 [DP 图像配方](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/train_diffusion_unet_image_workspace.yaml#L26-L54)的噪声预测和 100 步 DDPM 采样，训练时加 `policy.decoder.prediction_type=epsilon policy.decoder.sampler=ddpm policy.decoder.num_inference_steps=100`。更换预测目标需要重新训练。
- [FlowMatch](dexmani_policy/models/action/denoising/flow.py) 从 `t=0` 的噪声积分到 `t=1` 的动作，速度目标为 `action - noise`。与 [π0.5](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py#L197-L228) 和 [SmolVLA](https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/smolvla/modeling_smolvla.py#L742-L773) 对照时，按 `t=1-s` 换算时间方向。

## 部署与扩展

接入自定义控制循环时，使用[部署接口](dexmani_policy/deployment.py)加载主策略。

1. 用 `from dexmani_policy.deployment import load_policy` 导入加载函数，执行 `policy = load_policy(run_dir)`。每回合开始时调用 `policy.reset_episode(seed=episode_seed)`。
2. 按 `policy.info.observation_fields` 收集原始观测。每个字段按时间堆叠最近 `policy.info.n_obs_steps` 帧，组成字典 `history`。回合开始时用首帧补齐。
3. `policy.predict(history)` 返回形状为 `[future_steps, control_action_dim]` 的物理动作。参考[评测控制循环](dexmani_policy/evaluation/runners/base.py)，执行前 `policy.info.n_action_steps` 步后更新观测并重新预测。

**真机执行前须核对动作模式、坐标系、单位、关节顺序和控制周期。** 离线分析可用 `policy.predict_batch(obs)` 处理数据集已预处理的批量观测。

新增方法时，在 [`models/`](dexmani_policy/models) 实现网络，在 [`policies/`](dexmani_policy/policies) 组合观测与动作模块并定义训练目标，最后添加[策略配方](dexmani_policy/configs)。扩展现有方法可参考 [SAR-HQ](dexmani_policy/configs/sar_hq.yaml) 如何继承 Hand Query。
