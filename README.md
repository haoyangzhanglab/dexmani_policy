# DexMani Policy

DexMani Policy 从仿真或真机示教中学习机械臂与灵巧手的协同操作。12 个策略配方共用训练流程，可在 DexManiSim 和 DexJoCo 中闭环评测，比较**观测编码、动作表示和生成方法**。

[选择策略](#策略配方) · [准备数据](data/README.md) · [本地训练](#安装与数据准备) · [服务器训练](SSH服务器训练部署.md) · [两阶段训练](#两阶段训练) · [评测与回放](#闭环评测与回放) · [消融实验](#批量消融与结果汇总)

## 整体架构

策略根据最近几帧观测预测一段动作。**训练时**，观测和动作标签取自同一条示教。**闭环运行时**，机器人只执行预测序列的前几步，策略再根据新观测重新规划。

```mermaid
flowchart LR
    D["示教窗口"] -->|观测历史| E["观测编码器"]
    E -->|条件特征| M["动作模型"]
    D -->|动作标签| L["训练损失"]
    M -->|预测值| L
    M -->|解码| A["动作序列"]
    A -->|执行前几步| R["模拟器或机器人"]
    R -->|更新观测| E
```

| 核心模块 | 在实验中的作用 |
| --- | --- |
| [数据集](dexmani_policy/datasets) | 按示教来源划分数据，在回合内采样窗口，只用训练数据拟合归一化参数 |
| [观测编码器](dexmani_policy/models/obs) | 将图像、点云、本体状态或触觉转换为全局特征或局部 token |
| [动作模型](dexmani_policy/models/action) | 直接回归动作，或通过扩散、流匹配迭代生成动作。部分策略先用[码本或 VAE](dexmani_policy/models/action/hand_codec)编码动作 |
| [策略](dexmani_policy/policies) | 组合编码器和动作模型，定义损失，将预测还原为机器人控制量 |
| [训练](dexmani_policy/training)与[部署](dexmani_policy/deployment.py) | 将配置、归一化参数与模型权重存入断点。部署时从断点恢复策略，由[评测器](dexmani_policy/evaluation)接入模拟器 |

### 从观测到动作

以 [Hand Query](dexmani_policy/policies/hand_query.py) 为例，[编码器](dexmani_policy/models/obs/fusion/hand_query.py)用腕部和五个指尖查询场景点云，触觉力调制对应的指尖查询。[DiT-X](dexmani_policy/models/action/backbones/ditx.py) 根据手部特征预测速度场，[流匹配解码器](dexmani_policy/models/action/denoising/flow.py)从噪声逐步生成关节目标。

Hand Query 默认读取 `t−1` 和 `t` 两帧观测，返回从 `t` 开始的 **15 步动作**。执行前 **8 步**后，策略用 `t+7` 和 `t+8` 的观测重新规划。各策略的训练窗口和执行步数见[时间窗口对照](data/README.md#观测与动作的时间对齐)。

## 策略配方

用 `--config-name` 选择 [`configs/`](dexmani_policy/configs) 下的配方。两张表描述本仓库的单臂实现，输入见[观测字段表](data/README.md#各配方的观测)。环境为「两者」时默认使用 DexManiSim，加 `eval=dexjoco` 可切换到 DexJoCo。

| 配方 | 环境 | 观测与动作生成 |
| --- | --- | --- |
| [`hand_query`](dexmani_policy/configs/hand_query.yaml) | DexManiSim | 融合手部几何、场景点云与触觉，用 DiT-X 做流匹配 |
| [`sar_hq`](dexmani_policy/configs/sar_hq.yaml) | DexManiSim | 扩展 Hand Query，让动作 token 在[指定网络层](dexmani_policy/models/action/backbones/dual_crossattn_ditx.py)再次查询场景 |
| [`dp`](dexmani_policy/configs/dp.yaml) | 两者 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 用 RGB 和本体状态引导条件 U-Net 去噪 |
| [`dp3`](dexmani_policy/configs/dp3.yaml) | 两者 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 将点云编码成全局特征，与本体状态一起引导扩散 |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) | DexManiSim | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 用手部点云、物体点云和关节状态引导扩散，可预训练观测编码器 |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 两者 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 保留逐点特征，联合训练流匹配和一致性目标 |

### RGB 与点云融合

以下六个配方共用[融合编码器](dexmani_policy/models/obs/fusion/rgb_point.py)。它将局部点云的中心投影到图像特征网格，融合几何与视觉信息，再加入本体状态。比较动作表示时，可选 `flowmatch` 作为直接生成臂手动作的基线。

| 配方 | 环境 | 动作表示与生成 |
| --- | --- | --- |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 两者 | 用 DiT-X 在连续动作空间做[流匹配](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/configs/sat.yaml) | 两者 | [SAT](https://github.com/XiaohanLei/SAT) 把每个动作维度的整段轨迹作为一个 token，做流匹配 |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) | DexJoCo | [HanToken](https://aus.bot/research/hantoken/) 分别编码腕部和手指状态，一次前向回归整段动作 |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 两者 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 联合生成手臂动作与手姿在有序码本中的连续位置 |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | 参考 [CoLA-Flow](https://arxiv.org/abs/2601.23087)，用时序 VAE 压缩动作片段，在潜空间做流匹配 |
| [`ldp_flow`](dexmani_policy/configs/ldp_flow.yaml) | DexJoCo | 参考 [LDP](https://arxiv.org/abs/2606.08657)，用点云和本体状态作为时序 VAE 的条件，在潜空间做流匹配 |

## 安装与数据准备

建议使用 Python 3.10。先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt -e .
```

使用点云采样或近邻分组的配方还需单独安装匹配的 PyTorch3D，包括下文的 Hand Query 和 FlowMatch。按[数据指南](data/README.md)准备 Zarr 示教和视觉权重。离线训练无需安装模拟器。

## 训练

训练与推理默认使用 **FP32**。配方从 [`common/`](dexmani_policy/configs/common) 继承通用设置。训练时，[`eval`](dexmani_policy/configs/eval) 选择环境、状态字段和动作空间，与 `task_name` 共同确定示教路径。闭环评测需[单独启动](#运行评测)。

按任务选择一个示例，每次新实验使用独立的 `RUN` 目录。可在命令末尾加 `--cfg job --resolve` 预览配置。使用远程 GPU 时见 [SSH 训练指南](SSH服务器训练部署.md)。

**DexManiSim · Hand Query** 从 `pour` 选取最多 100 条示教，执行 50,000 次优化器更新。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 training.total_steps=50000 hydra.run.dir="$RUN"
```

**DexJoCo · FlowMatch** 使用 `water_plant` 的 RGB、点云与本体状态，默认冻结 DINOv2-Small。其他 `vision` 选项见[视觉权重](data/README.md#视觉权重)。

```bash
./scripts/download_pretrained.sh dinov2
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch eval=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

`$RUN` 下的 `config.yaml` 保存实际配置，`metrics.jsonl` 记录训练指标。续训、评测和部署默认读取 `checkpoints/latest.pt`。

### 断点续训

`training.total_steps` 决定主策略的总更新次数和学习率计划。分段训练时，首次启动就设好总预算，加 `+max_updates=5000` 可在完成 5,000 次更新后保存并退出。

```bash
python -m dexmani_policy.resume --run "$RUN"
```

续训核对数据划分，恢复优化器和随机状态，默认跑完剩余预算。加 `--max-updates 5000` 可限制本次追加的更新次数。

## 两阶段训练

`dqrise`、`cola_flow` 和 `ldp_flow` 需要先学习动作表示，`cordvip` 可选预训练观测编码器。先用 [`pretrain/`](dexmani_policy/configs/pretrain) 配方将产物保存到 `PRE`，再按表中参数载入，在新的 `RUN` 目录训练主策略。

| 主策略 | 第一阶段 `--config-name` | 主策略加载参数 |
| --- | --- | --- |
| `dqrise` · XHand | `pretrain/vqvae` 或 `pretrain/vqvae_xhand` | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro | `pretrain/vqvae_allegro` | `eval=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | `pretrain/temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `ldp_flow` | `pretrain/conditional_temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip` | [生成接触标签](data/README.md#cordvip-接触标签)后运行 `pretrain/cordvip` | `initialization.encoder="$PRE/encoder.pt"` |

以 `cola_flow` 为例，两阶段使用相同的任务、训练示教和时间窗口。主策略冻结第一阶段学到的时序 VAE，用动作片段的后验均值作为流匹配目标。

```bash
./scripts/download_pretrained.sh dinov2
PRE=experiments/pretrain/temporal_vae/water_plant/run01
python -m dexmani_policy.train --config-name=pretrain/temporal_vae \
  task_name=water_plant hydra.run.dir="$PRE"

RUN=experiments/cola_flow/water_plant/run01
python -m dexmani_policy.train --config-name=cola_flow task_name=water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt" hydra.run.dir="$RUN"
```

VQ-VAE 按 `training.num_epochs` 训练并导出码本。CordViP 在预训练完成后导出编码器。两个阶段拟合和选模用过的示教都计入[示教预算](data/README.md#留出集与示教预算)。

## 闭环评测与回放

### 运行评测

沿用本地训练或[从服务器取回](SSH服务器训练部署.md#取回结果并在本地评测)的主策略目录 `RUN`。[评测器](dexmani_policy/evaluation/evaluator.py)根据断点配置重建策略并选择模拟器。训练启用 EMA 时默认使用 EMA 权重。

以下示例假设模拟器仓库与本项目同级。按环境选择一组命令，安装只需执行一次。

**[DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim)** 需要支持 CUDA 和 Vulkan 的 NVIDIA GPU。各评测组从同一场景池无放回抽样。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**[DexJoCo](https://github.com/haoyangzhanglab/dexjoco)** 在 `rand_obj` 下逐回合重置物体布局。评测和回放都用 `run_policy.sh` 启动，该脚本会激活 Conda 环境 `policy`。请将本项目和 DexJoCo 安装在该环境中。

```bash
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

默认用评测种子 `0 1 2` 各运行 50 回合，共 150 回合。评测设置、逐回合结果和成功率写入 `$RUN/eval/<评测目录>/result_details.json`。

比较策略时固定评测种子、顺序和每组回合数。`--action-steps` 决定每次重规划前执行几步动作，`--inference-steps` 决定扩散或流匹配生成一段动作时迭代几次。

### 回放单个回合

评测时加 `--video` 可直接保存视频。要事后导出 RGB、深度和点云，用 `--save-replay` 记录初始条件和执行过的动作。下面用 `pour` 模型评测一个回合，再将回放结果导出到 `$EVAL/exports/`。每次评测使用新的输出目录。

```bash
RUN=experiments/hand_query/pour/run01
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

## 批量消融与结果汇总

比较触觉对 Hand Query 的影响时，用 `dataset.seed` 固定示教划分，用 `training.seed` 做独立重复。下面的命令训练 6 个模型，每个模型在相同的 150 个场景上评测。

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

[汇总程序](dexmani_policy/evaluation/summarize.py)读取各实验的 `eval/paper`，按任务、策略和 `--by` 指定的变量分组。组内只改变训练种子，每个种子保留一次。这里得到两行结果，分别对应开启和关闭触觉。

| 结果文件 | 如何解读 |
| --- | --- |
| `result_details.json` | **跨评测种子**，`success_rate_mean` 和 `success_rate_std` 是单个模型各组成功率的均值和样本标准差。`avg_steps` 是成功回合首次达到成功条件的平均步数 |
| `results.csv` | **跨训练种子**，`success_pct` 是同组模型成功率的等权平均值，以百分数表示。`train_std_pp` 是模型间的样本标准差，单位为百分点 |

## 部署与扩展

1. 从 [`dexmani_policy.deployment`](dexmani_policy/deployment.py) 导入 `load_policy`，用 `policy = load_policy(run_dir)` 恢复主策略。每回合开始时调用 `policy.reset_episode(seed=episode_seed)`。
2. 对 `policy.info.observation_fields` 中的每个字段，按时间顺序堆叠最近 `policy.info.n_obs_steps` 帧组成字典 `history`，起始时用首帧补齐。
3. `policy.predict(history)` 返回形状为 `[future_steps, control_action_dim]` 的物理动作。[控制循环](dexmani_policy/evaluation/runners/base.py)执行前 `n_action_steps` 步再规划。真机执行前须核对动作模式、坐标系、单位、关节顺序和控制周期。

新增方法时，在 [`models/`](dexmani_policy/models) 实现编码器或动作网络，在 [`policies/`](dexmani_policy/policies) 定义训练目标和动作解码，再添加策略配方。只修改现有策略的一部分时，可参考 [SAR-HQ](dexmani_policy/configs/sar_hq.yaml) 继承基础配方。
