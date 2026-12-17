# DexMani Policy

DexMani Policy 从仿真或真机示教中学习单臂与灵巧手的协同操作。仓库提供 12 个策略配方，支持在 [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) 和 [DexJoCo](https://github.com/haoyangzhanglab/dexjoco) 中闭环评测。可以在同一任务和示教划分上比较传感器组合、观测编码和动作生成方法。

[整体架构](#整体架构) · [策略配方](#策略配方) · [数据准备](data/README.md) · [本地训练](#本地训练) · [远程训练](SSH服务器训练部署.md) · [闭环评测](#闭环评测与回放) · [消融实验](#批量消融与结果汇总) · [部署](#部署与扩展)

## 整体架构

策略根据最近几帧观测预测一段动作，执行前几步后用新观测重新规划。例如，Hand Query 默认输入 2 帧、预测 15 步、执行 8 步。

```mermaid
flowchart LR
    D["示教回合"] --> W["采样时间窗口"]
    W -->|观测历史| E["观测编码器"]
    E -->|条件特征| A["动作模型"]
    W -->|动作标签| L["训练损失"]
    A -->|训练预测| L
    A -->|推理解码| P["物理动作序列"]
    P -->|执行前几步| R["模拟器或机器人"]
    R -->|更新观测历史| E
```

- [数据集](dexmani_policy/datasets)按示教来源划分数据，在回合内对齐观测和动作。归一化参数只用训练集拟合。
- [策略](dexmani_policy/policies)组合[观测编码器](dexmani_policy/models/obs)和[动作模型](dexmani_policy/models/action)，定义训练目标和动作解码方式。[配方](dexmani_policy/configs)指定输入、模型和训练参数。
- [训练模块](dexmani_policy/training)将模型、归一化参数和实验配置保存到断点。[闭环评测](dexmani_policy/evaluation)和自定义控制循环通过同一[部署接口](dexmani_policy/deployment.py)恢复策略。

### 点云如何引导动作生成

Hand Query 和 FlowMatch 共用[点云编码模块](dexmani_policy/models/obs/pointcloud/transformer.py)。默认从每帧 1,024 个点中用最远点采样选出 128 个中心，编码各中心的近邻几何特征。两者给动作模型提供的条件不同。

- **[Hand Query](dexmani_policy/models/obs/fusion/hand_query.py)** 用腕部和五个指尖查询局部几何特征，触觉力调制指尖查询。每帧得到 6 个手部 token。
- **[FlowMatch](dexmani_policy/models/obs/fusion/semantic_point.py)** 将区域中心投影到图像，在 DINO 末层特征图上双线性采样，将语义特征加到几何特征上。无效投影保留原几何特征。经空间 Transformer 编码后，每帧提供 128 个场景 token 和 1 个本体状态 token。

## 策略配方

先按环境和示教中的[观测字段](data/README.md#各配方的观测)筛选策略，再用 `--config-name` 选择配方。表中标为“两者”的配方默认使用 DexManiSim，加 `eval=dexjoco` 切换到 DexJoCo。

### 图像、点云与手部交互

| 配方 | 支持环境 | 核心方法 |
| --- | --- | --- |
| [`hand_query`](dexmani_policy/configs/hand_query.yaml) | DexManiSim | 手部几何与触觉查询点云，用 DiT-X 和流匹配生成关节动作 |
| [`sar_hq`](dexmani_policy/configs/sar_hq.yaml) | DexManiSim | 在 Hand Query 基础上，让动作 token 在指定的 DiT-X 层再次查询场景 |
| [`dp`](dexmani_policy/configs/dp.yaml) | 两者 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 用图像和本体状态引导条件 U-Net 去噪 |
| [`dp3`](dexmani_policy/configs/dp3.yaml) | 两者 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 用全局点云特征和本体状态引导扩散 |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) | DexManiSim | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 编码手与物体的交互及臂手协同关系，引导扩散 |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 两者 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 保留逐点特征，联合训练流匹配和一致性目标 |

### RGB 与点云融合

以下策略共用语义点云编码器。比较动作表示时，可用 `flowmatch` 作为连续动作基线，固定[视觉骨干与增强设置](data/README.md#rgb-对照实验)。其中 `dqrise`、`cola_flow` 和 `ldp_flow` 需要[两阶段训练](#两阶段训练)。

| 配方 | 支持环境 | 动作表示与生成 |
| --- | --- | --- |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 两者 | 语义点云基线，用 DiT-X 在连续动作空间做[流匹配](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/configs/sat.yaml) | 两者 | [SAT](https://github.com/XiaohanLei/SAT) 将每个动作维度的整段轨迹编码为一个 token，做流匹配 |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) | DexJoCo | [HanToken](https://aus.bot/research/hantoken/) 分别编码腕部和手指状态，一次前向回归整段动作 |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 两者 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 联合生成手臂动作和手姿在有序码本中的位置 |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | [CoLA-Flow](https://arxiv.org/abs/2601.23087) 用时序 VAE 压缩动作片段，在潜空间做流匹配 |
| [`ldp_flow`](dexmani_policy/configs/ldp_flow.yaml) | DexJoCo | [LDP](https://arxiv.org/abs/2606.08657) 用点云和本体状态作为时序 VAE 的条件，在潜空间做流匹配 |

## 本地训练

### 安装与数据准备

以下命令在仓库根目录执行。推荐 Python 3.10，先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再安装项目依赖。

```bash
python -m pip install -r requirements.txt -e .
```

Hand Query、FlowMatch 等使用最远点采样和近邻分组的策略还需安装匹配的 PyTorch3D。离线训练无需安装模拟器。按[数据指南](data/README.md)准备任务的 Zarr 示教和视觉权重，使用服务器时可直接转到 [SSH 训练指南](SSH服务器训练部署.md)。

### 启动训练

选择下面一组命令。每次新训练使用独立的 `RUN` 目录，续训、评测和部署沿用该目录。主策略默认训练 50,000 次优化器更新，可用 `training.total_steps` 调整。只查看配置时，在单次训练命令末尾加 `--cfg job --resolve`。

**DexManiSim · Hand Query** 使用 `pour` 的最多 100 条示教。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 hydra.run.dir="$RUN"
```

**DexJoCo · FlowMatch** 使用 `water_plant` 示教和冻结的 DINOv3-S/16。

```bash
./scripts/download_pretrained.sh
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch eval=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 断点续训

`$RUN` 下的 `config.yaml` 记录实验配置，`metrics.jsonl` 记录训练指标。训练中断后，保留原示教，用下面的命令从 `checkpoints/latest.pt` 恢复模型、优化器和训练进度。

```bash
python -m dexmani_policy.resume --run "$RUN"
```

### 两阶段训练

第一阶段学习动作表示或观测编码器，第二阶段用其产物初始化主策略。两个阶段共用[训练入口](dexmani_policy/train.py)，输出到不同目录。下表中 `PRE` 是第一阶段目录。

| 主策略 | 第一阶段 `--config-name` | 第二阶段加载参数 |
| --- | --- | --- |
| `dqrise` · XHand | `pretrain/vqvae` 或 `pretrain/vqvae_xhand` | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro | `pretrain/vqvae_allegro` | `eval=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | `pretrain/temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `ldp_flow` | `pretrain/conditional_temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip`（可选） | [生成接触标签](data/README.md#cordvip-接触标签)后运行 `pretrain/cordvip` | `initialization.encoder="$PRE/encoder.pt"` |

预训练用到的示教也计入[实验预算](data/README.md#留出集与示教预算)。完整的两阶段命令见 [CoLA-Flow 远程示例](SSH服务器训练部署.md#两阶段训练)。

## 闭环评测与回放

### 运行评测

将 `RUN` 设为本地训练或[从服务器取回](SSH服务器训练部署.md#取回结果并在本地评测)的主策略目录。评测器从最新断点恢复策略和环境配置，训练启用 EMA 时默认用 EMA 权重。以下假设模拟器仓库与本项目同级，按环境选择一组命令，安装只需一次。

**DexManiSim** 需要支持 CUDA 和 Vulkan 的 NVIDIA GPU。评测从场景池无放回抽样，与训练、留出或同任务预训练场景重叠时会报错。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo** 在 `rand_obj` 下逐回合随机化物体布局。两个项目均安装在 Conda 环境 `policy` 中，评测和回放都用 `run_policy.sh` 启动。

```bash
conda activate policy
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

默认评测种子为 `0 1 2`，每个种子 50 回合，共 150 回合。逐回合结果和成功率写入 `$RUN/eval/<评测目录>/result_details.json`。

### 回放单个回合

直接保存视频用 `--video`。若需事后导出 RGB、深度和点云，用 `--save-replay` 记录初始条件与实际执行的动作。下面在 DexManiSim 中评测一个回合并回放，`EVAL` 使用新目录，导出结果位于 `$EVAL/exports/`。

```bash
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

## 批量消融与结果汇总

以 Hand Query 的触觉消融为例。固定 `dataset.seed` 复用示教划分，分别用三个 `training.seed` 训练有触觉和无触觉的模型。各组使用相同的评测种子、顺序、回合数和重规划间隔。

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

[汇总程序](dexmani_policy/evaluation/summarize.py)先计算每个模型的成功率，再按触觉开关分组。`results.csv` 中的 `success_pct` 是跨训练种子的平均成功率（%），`train_std_pp` 是跨训练种子的样本标准差（百分点）。

## 部署与扩展

从 [`dexmani_policy.deployment`](dexmani_policy/deployment.py) 导入 `load_policy`，用 `policy = load_policy(run_dir)` 加载策略。每回合开始时清空控制器保存的观测历史，并调用 `policy.reset_episode(seed=episode_seed)`。随后循环执行三步。

1. 按 `policy.info.observation_fields` 收集原始观测，按时间顺序堆叠最近 `policy.info.n_obs_steps` 帧。历史不足时复制首帧。
2. 调用 `policy.predict(history)` 得到形状为 `[future_steps, control_action_dim]` 的物理动作序列。
3. 执行前 `policy.info.n_action_steps` 步，更新观测后[重新规划](data/README.md#观测与动作的时间对齐)。

**真机执行前须核对动作模式、坐标系、单位、关节顺序和控制周期。** 使用语义点云时还须核对[图像分辨率与相机标定](data/README.md#图像与相机标定)。

新增方法可参考 [SAR-HQ 配方](dexmani_policy/configs/sar_hq.yaml)与[策略实现](dexmani_policy/policies/sar_hq.py)，复用现有模型和训练流程。
