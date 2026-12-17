# DexMani Policy

DexMani Policy 用仿真或真机示教学习机械臂与灵巧手的协同操作。仓库提供 12 个单臂策略配方，可在 [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) 和 [DexJoCo](https://github.com/haoyangzhanglab/dexjoco) 中闭环评测。研究时可以固定任务与示教，分别比较观测编码、动作表示和生成方法。

[整体架构](#整体架构) · [选择策略](#策略配方) · [准备数据](data/README.md) · [本地训练](#安装与数据准备) · [远程训练](SSH服务器训练部署.md) · [闭环评测](#闭环评测与回放) · [部署](#部署与扩展)

## 整体架构

**策略把最近几帧观测映射为一段动作。** 训练时，模型从示教窗口中学习观测与动作的关系。执行时，控制器只执行预测序列的前几步，再用最新观测重新规划。

```mermaid
flowchart LR
    D["示教回合"] --> W["观测与动作窗口"]
    W -->|观测历史| E["观测编码器"]
    E -->|条件特征| A["动作模型"]
    W -->|动作标签| L["训练目标"]
    A -->|模型预测| L
    A -->|推理与解码| P["物理动作序列"]
    P -->|执行前几步| R["模拟器或机器人"]
    R -->|更新观测历史| E
```

| 模块 | 在实验中的作用 |
| --- | --- |
| [数据集](dexmani_policy/datasets) | 按示教来源划分数据，在回合内对齐观测和动作，用训练集拟合归一化参数 |
| [观测编码器](dexmani_policy/models/obs) | 将图像、点云、本体状态或触觉编码为全局特征或局部 token |
| [动作模型](dexmani_policy/models/action) | 在连续动作、手姿码本或潜空间中建模动作序列 |
| [策略](dexmani_policy/policies) | 组合编码器和动作模型，定义训练目标，将预测解码为物理动作 |
| [训练](dexmani_policy/training)与[部署](dexmani_policy/deployment.py) | 训练保存模型、归一化参数和实验配置，部署从断点恢复策略，供[闭环评测](dexmani_policy/evaluation)或自定义控制循环调用 |

### 点云特征如何进入动作模型

以 Hand Query 和 FlowMatch 为例，两者默认用[点云分块模块](dexmani_policy/models/obs/pointcloud/transformer.py)把每帧 1,024 个点编码为 128 个局部几何 token，再以不同方式构造动作模型的条件。

- **[Hand Query](dexmani_policy/models/obs/fusion/hand_query.py)** 用腕部位姿和五个指尖的位置构造查询，利用触觉力调制指尖查询，再从点云中提取交互特征。动作模型每帧接收 6 个手部 token。
- **[FlowMatch](dexmani_policy/models/obs/fusion/semantic_point.py)** 将局部区域中心投影到图像特征图，采样 DINO 语义特征并以残差方式加入几何 token。投影无效时保留原几何特征。空间 Transformer 建模各区域的关系，动作模型每帧接收 128 个场景 token 和 1 个本体状态 token。

## 策略配方

`--config-name` 选择策略。支持两个环境的配方默认使用 DexManiSim，加 `eval=dexjoco` 可切换到 DexJoCo。按[观测字段表](data/README.md#各配方的观测)核对示教后，再选择训练方式。

| 配方 | 支持环境 | 观测与动作建模 |
| --- | --- | --- |
| [`hand_query`](dexmani_policy/configs/hand_query.yaml) | DexManiSim | 手部几何与触觉查询点云，用 DiT-X 和流匹配生成关节动作 |
| [`sar_hq`](dexmani_policy/configs/sar_hq.yaml) | DexManiSim | 在 Hand Query 基础上，让动作 token 在指定的 DiT-X 层再次查询场景 |
| [`dp`](dexmani_policy/configs/dp.yaml) | 两者 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 用图像和本体状态引导条件 U-Net 去噪 |
| [`dp3`](dexmani_policy/configs/dp3.yaml) | 两者 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 用全局点云特征和本体状态引导扩散 |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) | DexManiSim | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 编码手与物体的交互及臂手协同关系，引导扩散 |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 两者 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 保留逐点特征，联合训练流匹配和一致性目标 |

### RGB 与点云融合

以下六个策略共用[语义点云编码器配置](dexmani_policy/configs/common/semantic_point.yaml)。比较动作表示时，可用 `flowmatch` 作为连续动作基线。

| 配方 | 支持环境 | 动作表示与生成 |
| --- | --- | --- |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 两者 | 语义点云基线，用 DiT-X 在连续动作空间做[流匹配](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/configs/sat.yaml) | 两者 | [SAT](https://github.com/XiaohanLei/SAT) 将每个动作维度的整段轨迹编码为一个 token，做流匹配 |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) | DexJoCo | [HanToken](https://aus.bot/research/hantoken/) 分别编码腕部和手指状态，一次前向回归整段动作 |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 两者 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 联合生成手臂动作和手姿在有序码本中的位置 |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | [CoLA-Flow](https://arxiv.org/abs/2601.23087) 用时序 VAE 压缩动作片段，在潜空间做流匹配 |
| [`ldp_flow`](dexmani_policy/configs/ldp_flow.yaml) | DexJoCo | [LDP](https://arxiv.org/abs/2606.08657) 用点云和本体状态作为时序 VAE 的条件，在潜空间做流匹配 |

`dqrise`、`cola_flow` 和 `ldp_flow` 需要[两阶段训练](#两阶段训练)。`cordvip` 可选用预训练编码器。其余配方可直接训练主策略。

## 安装与数据准备

以下命令均在仓库根目录执行。建议使用 Python 3.10，先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再安装项目依赖。

```bash
python -m pip install -r requirements.txt -e .
```

Hand Query、FlowMatch 等使用最远点采样或近邻分组的策略还需单独安装与 PyTorch、CUDA 匹配的 PyTorch3D。仅做离线训练时无需安装模拟器。

按[数据指南](data/README.md)将任务示教放入 `robot_data/`，将所需视觉权重放入 `data/pretrained/`。使用服务器 GPU 时，按 [SSH 远程训练指南](SSH服务器训练部署.md)上传数据并启动训练。

## 训练

[训练入口](dexmani_policy/train.py)根据策略、环境和 `task_name` 组合配方。主策略默认以 **FP32** 训练和推理，每次训练执行 **50,000 次优化器更新**。可用 `training.total_steps` 调整预算。在单次训练命令末尾加 `--cfg job --resolve` 可预览完整配置。

选择下面一组命令。每次新训练使用独立的 `RUN` 目录，续训、评测和部署都通过该目录找到同一个实验。

### DexManiSim 上的 Hand Query

使用 `robot_data/dexmani_sim/pour.zarr` 中最多 100 条示教。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 hydra.run.dir="$RUN"
```

### DexJoCo 上的 FlowMatch

使用 `robot_data/dexjoco/water_plant.zarr` 和默认冻结的 DINOv3-S/16。

```bash
./scripts/download_pretrained.sh
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch eval=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 断点续训

主策略在 `$RUN` 中保存实际配置 `config.yaml`、指标 `metrics.jsonl` 和最新断点 `checkpoints/latest.pt`。训练中断后，用原来的示教和实验目录恢复模型、优化器、随机状态及学习率计划。

```bash
python -m dexmani_policy.resume --run "$RUN"
```

### 两阶段训练

先用[预训练配方](dexmani_policy/configs/pretrain)学习动作表示或观测编码器，再用其输出初始化主策略。`PRE` 表示第一阶段目录，`RUN` 表示主策略目录。两阶段需遵守相同的[示教预算与留出规则](data/README.md#两阶段训练如何计算示教数)。

| 主策略 | 第一阶段 `--config-name` | 第二阶段加载参数 |
| --- | --- | --- |
| `dqrise` · XHand | `pretrain/vqvae` 或 `pretrain/vqvae_xhand` | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro | `pretrain/vqvae_allegro` | `eval=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | `pretrain/temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `ldp_flow` | `pretrain/conditional_temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip`（可选） | [生成接触标签](data/README.md#cordvip-接触标签)后运行 `pretrain/cordvip` | `initialization.encoder="$PRE/encoder.pt"` |

以 `cola_flow` 为例，第一阶段用动作序列训练时序 VAE，第二阶段冻结 VAE，用语义点云特征引导潜空间中的动作生成。

```bash
PRE=experiments/pretrain/temporal_vae/water_plant/run01
python -m dexmani_policy.train --config-name=pretrain/temporal_vae \
  task_name=water_plant hydra.run.dir="$PRE"

./scripts/download_pretrained.sh
RUN=experiments/cola_flow/water_plant/run01
python -m dexmani_policy.train --config-name=cola_flow task_name=water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt" hydra.run.dir="$RUN"
```

## 闭环评测与回放

### 运行评测

将 `RUN` 设为本地训练或[从服务器取回](SSH服务器训练部署.md#取回结果并在本地评测)的主策略目录。[评测器](dexmani_policy/evaluation/evaluator.py)从最新断点恢复策略与环境设置，训练启用 EMA 时默认加载 EMA 权重。以下假设模拟器仓库与本项目同级，按训练环境选择一组命令，安装只需执行一次。

**DexManiSim** 需要支持 CUDA 和 Vulkan 的 NVIDIA GPU。评测从场景池中无放回抽样，若与训练、留出或同任务预训练的场景重叠，评测会停止并报告冲突。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo** 在 `rand_obj` 设置下逐回合重置物体布局。请将两个项目安装在 Conda 环境 `policy` 中，评测和回放都通过 `run_policy.sh` 启动。

```bash
conda activate policy
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

默认使用评测种子 `0 1 2`，每个种子 50 回合，共 150 回合。逐回合结果及成功率保存在 `$RUN/eval/<评测目录>/result_details.json`。比较策略时固定示教预算、评测种子及顺序、回合数和重规划间隔，并报告采样器与推理步数。

### 回放单个回合

评测时加 `--video` 可直接保存视频。若需事后导出 RGB、深度和点云，评测时加 `--save-replay`，记录初始条件和实际执行的动作。下面以 DexManiSim 为例，使用新的评测目录，回放结果写入 `$EVAL/exports/`。

```bash
RUN=experiments/hand_query/pour/run01
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

## 批量消融与结果汇总

以 Hand Query 的触觉消融为例。固定 `dataset.seed` 复用示教划分，分别用三个 `training.seed` 训练有触觉和无触觉的模型。六次训练使用相同的评测场景和顺序。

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

`result_details.json` 的 `success_rate_mean` 和 `success_rate_std` 描述同一模型在不同评测种子下的表现。[汇总程序](dexmani_policy/evaluation/summarize.py)按触觉开关分组，`results.csv` 中的 `success_pct` 是跨训练种子的平均成功率（%），`train_std_pp` 是样本标准差（百分点）。

## 部署与扩展

[部署接口](dexmani_policy/deployment.py)可直接接入自定义控制循环。用 `policy = load_policy(run_dir)` 加载策略，每回合开始时调用 `policy.reset_episode(seed=episode_seed)`。

1. 按 `policy.info.observation_fields` 收集原始观测，每个字段按时间堆叠最近 `policy.info.n_obs_steps` 帧。起始历史不足时复制首帧。
2. 调用 `policy.predict(history)` 得到形状为 `[future_steps, control_action_dim]` 的物理动作序列。
3. 执行前 `policy.info.n_action_steps` 步，更新观测历史后重新预测。默认 Hand Query 输入 2 帧、返回 15 步、执行 8 步，详见[时间对齐](data/README.md#观测与动作的时间对齐)。

**真机执行前须核对动作模式、坐标系、单位、关节顺序和控制周期。**

新增方法时，在 [`models/`](dexmani_policy/models) 实现网络，在 [`policies/`](dexmani_policy/policies) 组合模块并定义训练目标，在 [`configs/`](dexmani_policy/configs) 添加配方。基于现有策略扩展可参考 [SAR-HQ](dexmani_policy/configs/sar_hq.yaml)。
