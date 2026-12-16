# DexMani Policy

DexMani Policy 用仿真或真机示教训练灵巧操作策略，支持在 DexManiSim 和 DexJoCo 中闭环评测。研究者可以在同一任务上比较观测编码、臂手动作表示和动作序列生成方法。

[策略配方](#策略配方) · [数据与权重](data/README.md) · [安装与训练](#安装与数据准备) · [远程训练](SSH服务器训练部署.md) · [评测与回放](#闭环评测与回放) · [消融实验](#批量消融与结果汇总) · [两阶段训练](#两阶段训练)

## 整体架构

```mermaid
flowchart LR
    D["Zarr 示教"] --> W["观测历史与动作标签"]
    W --> T["训练策略"]
    T -->|模型断点| P["策略推理"]
    P -->|执行前几步动作| E["模拟器或真机"]
    E -->|更新观测历史| P
```

[Hydra 配方](dexmani_policy/config)将环境、数据和策略组合成一次实验。训练时按配置[构建策略](dexmani_policy/models/build.py)，推理时用断点中的配置和权重恢复同一模型。

| 核心模块 | 在实验中的作用 |
| --- | --- |
| [数据集](dexmani_policy/datasets) | 按原始示教划分数据，在回合内采样对齐的观测和动作 |
| [观测编码器](dexmani_policy/models/obs) | 从图像、点云、本体状态、手部几何或触觉中提取条件特征 |
| [动作模型](dexmani_policy/models/action) | 组合[动作网络](dexmani_policy/models/action/backbones)与[扩散或流匹配](dexmani_policy/models/action/denoising)等生成方法，可用[码本或 VAE](dexmani_policy/models/action/hand_codec)改变动作表示 |
| [策略](dexmani_policy/policies) | 组装编码器和动作模型。`compute_loss` 计算训练损失，`predict_action` 预测从当前时刻开始的动作 |
| [训练](dexmani_policy/training) | 拟合归一化参数，加载预训练权重，更新模型并保存断点 |
| [部署](dexmani_policy/deployment.py)与[评测](dexmani_policy/evaluation) | 恢复策略，按控制周期执行动作，在模拟器中统计任务成功率 |

### 从观测到动作

[Hand Query](dexmani_policy/policies/hand_query.py) 的[编码器](dexmani_policy/models/obs/fusion/hand_query.py)用腕部位姿和五个指尖的位置查询场景点云，触觉力调制对应的指尖查询。[DiT-X](dexmani_policy/models/action/backbones/ditx.py) 根据手部特征预测速度场，[Rectified Flow](dexmani_policy/models/action/denoising/flow.py) 沿速度场积分，将噪声变成关节动作序列。

以 Hand Query 的[默认窗口](dexmani_policy/config/common/train.yaml)为例，最后一帧观测与第一步待执行动作对齐，记为时刻 `t`。去掉历史动作后，`future_steps = horizon - n_obs_steps + 1`。

| 阶段 | 长度 | 覆盖时刻 |
| --- | --- | --- |
| 输入观测 | `n_obs_steps = 2` | `t−1`、`t` |
| 训练动作标签 | `horizon = 16` | `t−1` 至 `t+14` |
| 推理返回动作 | `future_steps = 15` | `t` 至 `t+14` |
| 本次执行 | `n_action_steps = 8` | 执行 `t` 至 `t+7`，在 `t+8` 重新规划 |

## 策略配方

训练时用 `--config-name` 选择配方。标注「两者」的配方默认使用 DexManiSim，加 `env=dexjoco` 可切换数据路径、动作空间和评测环境。下表以单臂任务为例，输入见[观测字段表](data/README.md#各配方的观测)。

### 观测编码与动作生成

| 配方 | 环境 | 核心方法 |
| --- | --- | --- |
| [`hand_query`](dexmani_policy/config/hand_query.yaml) | DexManiSim | 手部查询提取场景特征，DiT-X 以手部特征为条件做流匹配 |
| [`sar_hq`](dexmani_policy/config/sar_hq.yaml) | DexManiSim | 在 Hand Query 基础上，让[动作网络](dexmani_policy/models/action/backbones/dual_crossattn_ditx.py)在指定层额外查询场景特征 |
| [`dp`](dexmani_policy/config/dp.yaml) | 两者 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 用 RGB 和本体状态引导条件 U-Net 去噪 |
| [`dp3`](dexmani_policy/config/dp3.yaml) | 两者 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 用全局点云特征替代图像特征，复用 DP 的扩散模型 |
| [`cordvip`](dexmani_policy/config/cordvip.yaml) | DexManiSim | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 用手部点云、物体点云和关节状态引导扩散，可预训练交互编码器 |
| [`maniflow`](dexmani_policy/config/maniflow.yaml) | 两者 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 保留逐点特征，用双时间条件 DiT-X 做流匹配和一致性训练 |

### RGB 与点云融合

以下策略共用[融合编码器](dexmani_policy/models/obs/fusion/rgb_point.py)，根据相机标定对齐图像和局部点云特征，再融合本体状态。在 DexJoCo 上比较动作表示时，可用 FlowMatch 对照手姿码本和时序 VAE。

| 配方 | 环境 | 动作表示与生成 |
| --- | --- | --- |
| [`flowmatch`](dexmani_policy/config/flowmatch.yaml) | 两者 | DiT-X 通过[流匹配](https://arxiv.org/abs/2210.02747)直接生成臂手动作 |
| [`sat`](dexmani_policy/config/sat.yaml) | 两者 | [SAT](https://github.com/XiaohanLei/SAT) 将每个动作维度的整段轨迹编码为一个 token，做流匹配 |
| [`hantoken`](dexmani_policy/config/hantoken.yaml) | DexJoCo | [HanToken](https://aus.bot/research/hantoken/) 分开编码腕部与手指状态，一次前向回归 32 步动作 |
| [`dqrise`](dexmani_policy/config/dqrise.yaml) | 两者 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 用流匹配联合生成手臂动作和手姿在码本中的连续排序值 |
| [`cola_flow`](dexmani_policy/config/cola_flow.yaml) | DexJoCo | [CoLA-Flow](https://arxiv.org/abs/2601.23087) 用无条件时序 VAE 压缩动作段，在潜空间做流匹配 |
| [`ldp_flow`](dexmani_policy/config/ldp_flow.yaml) | DexJoCo | [LDP-Flow](https://arxiv.org/abs/2606.08657) 用点云和本体状态作为时序 VAE 的条件，在潜空间做流匹配 |

## 安装与数据准备

以下命令在仓库根目录执行。建议使用 Python 3.10，先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再安装项目依赖。

```bash
python -m pip install -r requirements.txt -e .
```

使用最远点采样或近邻分组的策略还需安装与 PyTorch、CUDA 匹配的 PyTorch3D，包括 Hand Query、ManiFlow 和 FlowMatch。按[数据说明](data/README.md)准备 Zarr 示教和所需权重。离线训练无需模拟器。

## 训练

按环境选一组命令，每次新实验使用独立的 `RUN` 目录。在以下命令末尾加 `--cfg job --resolve` 可预览配置。远程运行见 [SSH 训练指南](SSH服务器训练部署.md)。

**DexManiSim · Hand Query** 从 `robot_data/dexmani_sim/pour.zarr` 选取最多 100 条示教，执行 50,000 次优化器更新。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 training.total_steps=50000 hydra.run.dir="$RUN"
```

**DexJoCo · FlowMatch** 读取 `robot_data/dexjoco/water_plant.zarr`，使用冻结的 DINOv2-Small 编码图像。

```bash
./scripts/download_pretrained.sh dinov2
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch env=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 断点续训

`$RUN/config.yaml` 记录训练配置，`metrics.jsonl` 记录损失和学习率。`checkpoints/latest.pt` 用于续训、评测和部署。

**`training.total_steps` 决定整个实验的学习率计划**，按梯度累积后的优化器更新计数。分段训练时，首次启动就设好总预算，再加 `+max_updates=5000` 限制本次只跑 5,000 次更新。续训会恢复模型、优化器和随机状态，沿用原学习率计划。

```bash
python -m dexmani_policy.resume --run "$RUN"
```

默认跑完剩余预算。续训时加 `--max-updates 5000` 可限制本次最多再更新 5,000 次。

## 闭环评测与回放

### 运行评测

沿用本地训练或[从服务器取回](SSH服务器训练部署.md#取回结果并在本地评测)的主策略目录 `RUN`。按环境选一组命令，假设模拟器仓库与本项目同级。安装命令只需执行一次。

**DexManiSim** 需要支持 CUDA 和 Vulkan 的 GPU。各评测组从同一场景池无放回抽样。比较策略时，须一次传入顺序相同的完整种子列表，保持每组回合数一致。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo** 在 `rand_obj` 下为每个评测种子创建一个环境，逐回合重置物体布局。评测和回放均通过 `run_policy.sh` 启动，该脚本会激活 Conda 环境 `policy`。

```bash
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

[评测器](dexmani_policy/evaluation/evaluator.py)默认加载最新断点，训练启用 EMA 时使用 EMA 权重。默认设置为 `--eval-seeds 0 1 2 --episodes-per-seed 50`，共 150 回合。训练设置、评测参数、逐回合结果和成功率保存在 `$RUN/eval/<评测目录>/result_details.json`。

- `--action-steps` 决定两次规划之间执行多少步动作。
- `--inference-steps` 决定扩散或流匹配模型生成一段动作需要多少步采样。DP、DP3 和 CordViP 默认用 10 步 DDIM，可加 `--sampler ddpm` 比较采样器。

### 回放单个回合

评测时加 `--video` 可直接保存视频。需要事后改变视角或导出深度、点云时，加 `--save-replay` 记录初始条件和实际执行的动作。下面用新的 `EVAL` 目录评测一个 DexManiSim 回合，再将 RGB、深度和点云导出到 `$EVAL/exports/`。

```bash
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

DexJoCo 单臂任务只看正面深度时，给[回放命令](dexmani_policy/replay_eval.py)加 `--cameras front --modalities depth --frame-stride 20`。

## 批量消融与结果汇总

以 Hand Query 的触觉消融为例，固定 `dataset.seed` 使两组使用相同示教。每个 `training.seed` 下分别训练有触觉和无触觉的模型，共 6 次训练。所有模型使用相同的评测种子和回合数。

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

| 统计范围 | 指标含义 |
| --- | --- |
| 单个模型，跨评测种子 | `result_details.json` 中的 `success_rate_mean` 和 `success_rate_std` 是各评测组成功率的均值和样本标准差。`avg_steps` 是成功回合首次满足成功条件的平均步数 |
| 同一实验组，跨训练种子 | `results.csv` 中的 `success_pct` 是各模型成功率的等权平均值，以百分数表示。`train_std_pp` 是训练种子间的样本标准差，单位为百分点 |

[汇总程序](dexmani_policy/evaluation/summarize.py)按任务、策略和 `--by` 指定的变量分组。比较扩散采样器时可用 `--by protocol.sampler protocol.inference_steps`。同一模拟器和任务的回合清单及顺序须一致，组内每个训练种子只出现一次，其他实验条件须相同。

## 两阶段训练

两阶段都用 `dexmani_policy.train`。先将预训练产物写入 `PRE`，再用下表中的参数在新目录 `RUN` 训练主策略。

| 主策略 | [第一阶段配方](dexmani_policy/config/pretrain) | 主策略加载参数 |
| --- | --- | --- |
| `dqrise` · XHand | `pretrain/vqvae` 或 `pretrain/vqvae_xhand` | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro | `pretrain/vqvae_allegro` | `env=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | `pretrain/temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `ldp_flow` | `pretrain/conditional_temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip`（可选） | [生成接触标签](data/README.md#cordvip-接触标签)后运行 `pretrain/cordvip` | `initialization.encoder="$PRE/encoder.pt"` |

- **手姿码本**按轮训练，试跑用 `training.num_epochs=1`。VQ-VAE 断点仅用于导出码本。`pretrain/vqvae` 和 `pretrain/vqvae_allegro` 使用最后一轮的码本。
- **时序 VAE** 与主策略使用相同的任务、训练示教和时间窗口。第二阶段冻结 VAE，在潜空间做流匹配，见 [CoLA-Flow 远程示例](SSH服务器训练部署.md#两阶段训练)。
- **CordViP 编码器**在预训练完成全部更新后自动导出为 `encoder.pt`。

### DQ-RISE 的示教预算

拟合和选择[手姿码本](dexmani_policy/training/pretrain/hand_codec/codebook.py)用过的示教都计入预算。以下示例固定 `dataset.seed`，让两个阶段共用 100 条示教。`pretrain/vqvae_xhand` 用打乱后的前 90 条拟合，用接下来的 10 条选择关节角平均绝对误差最小的码本。主策略使用全部 100 条。

```bash
PRE=experiments/pretrain/vqvae_xhand/pour/run01
python -m dexmani_policy.train --config-name=pretrain/vqvae_xhand task_name=pour \
  dataset.seed=42 dataset.max_train_episodes=90 hydra.run.dir="$PRE"

./scripts/download_pretrained.sh dinov2
RUN=experiments/dqrise/pour/run01
python -m dexmani_policy.train --config-name=dqrise task_name=pour \
  dataset.seed=42 dataset.max_train_episodes=100 \
  initialization.codebook="$PRE/codebook.npz" hydra.run.dir="$RUN"
```

默认要求预训练示教都属于主策略训练集。DQ-RISE 和 CordViP 有意使用额外示教或跨任务预训练时，在主策略命令中加 `+initialization.allow_extra_demos=true`，单列迁移结果。同任务的主策略留出集始终隔离。汇总表中的 `train_demos` 与 `extra_demos` 之和是去重后的总示教数。

## 部署

从 [`dexmani_policy.deployment`](dexmani_policy/deployment.py) 导入 `load_policy`，用 `policy = load_policy(run_dir)` 恢复策略。完整循环见 [EpisodeRunner](dexmani_policy/evaluation/runners/base.py)。

1. 每回合调用 `policy.reset_episode(seed=episode_seed)`。按 `policy.info.observation_fields` 收集最近 `n_obs_steps` 帧观测，起始时用首帧补齐。
2. 将各字段按时间堆叠成字典 `history`。`policy.predict(history)` 返回形状为 `[future_steps, control_action_dim]` 的物理动作。
3. 按 `control_dt_s` 的周期执行前 `n_action_steps` 步，再用新观测规划。真机执行前核对动作模式、坐标系、单位、关节顺序和控制周期。

## 扩展策略

调整参数用 Hydra 覆盖。长期复用的变体可在 `defaults` 中继承原配方，只写差异，见 [SAR-HQ](dexmani_policy/config/sar_hq.yaml)。新增算法主要涉及三处。

1. 在 [`models/`](dexmani_policy/models) 中实现可复用的观测编码器、动作网络或生成方法。
2. 在 [`policies/`](dexmani_policy/policies) 中组装策略并声明 `supported_action_keys`。回归策略可参考 [HanToken](dexmani_policy/policies/hantoken.py)。扩散和流匹配策略可复用 [DenoisingPolicy](dexmani_policy/policies/base.py)，特殊动作表示可参考 [DQ-RISE](dexmani_policy/policies/dqrise.py) 的 `encode_actions` 和 `decode_actions`。
3. 在 [`config/`](dexmani_policy/config) 中添加配方，设置 `policy_name` 和 `policy._target_`，声明观测字段、归一化方式与模型参数。
