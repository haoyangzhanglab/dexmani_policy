# DexMani Policy

DexMani Policy 用仿真或真机示教训练灵巧操作策略，支持在 DexManiSim 和 DexJoCo 中做闭环评测。研究者可以在同一任务上比较观测编码、臂手动作表示和动作序列生成方法。

[策略配方](#策略配方) · [数据与权重](data/README.md) · [安装与训练](#安装与数据准备) · [远程训练](SSH服务器训练部署.md) · [两阶段训练](#两阶段训练) · [评测与回放](#闭环评测与回放) · [消融实验](#批量消融与结果汇总) · [扩展策略](#扩展策略)

## 整体架构

训练和部署共用同一套[策略接口](dexmani_policy/policies/base.py)。训练时，`compute_loss` 根据观测历史和示教动作计算损失。闭环执行时，`predict_action` 从当前时刻开始预测一段动作。机器人执行前几步，再根据新观测重新规划。

| 环节 | 核心模块 | 职责 |
| --- | --- | --- |
| 定义实验 | [config/](dexmani_policy/config) | Hydra 将策略配方与[通用设置](dexmani_policy/config/common)、[环境配置](dexmani_policy/config/env)组合成一次实验 |
| 采样示教 | [datasets/](dexmani_policy/datasets) | 按原始示教划分数据，在回合内对齐观测历史和动作标签 |
| 组装策略 | [policies/](dexmani_policy/policies) | 每个策略一个文件，选择观测编码器、动作模型和损失函数 |
| 编码观测 | [models/obs/](dexmani_policy/models/obs) | 提取图像和点云特征，融合本体状态、手部几何或触觉 |
| 生成动作 | [models/action/](dexmani_policy/models/action) | [backbones/](dexmani_policy/models/action/backbones) 定义网络结构，[denoising/](dexmani_policy/models/action/denoising) 定义训练目标和采样过程，[hand_codec/](dexmani_policy/models/action/hand_codec) 提供手姿码本和动作 VAE |
| 训练模型 | [training/](dexmani_policy/training) | [初始化](dexmani_policy/training/initialization.py)时拟合归一化参数、加载预训练权重，[训练器](dexmani_policy/training/trainer.py)更新模型并保存断点 |
| 闭环执行 | [deployment.py](dexmani_policy/deployment.py) · [evaluation/](dexmani_policy/evaluation) | 从断点恢复策略，滚动更新观测，执行动作并统计任务成功率 |

以 [Hand Query](dexmani_policy/policies/hand_query.py) 为例，[编码器](dexmani_policy/models/obs/fusion/hand_query.py)用腕部位姿和五个指尖的位置查询场景点云，触觉力调制对应的指尖查询。[DiT-X](dexmani_policy/models/action/backbones/ditx.py) 以手部特征为条件预测速度场。[Rectified Flow](dexmani_policy/models/action/denoising/flow.py) 沿速度场积分，将噪声变成动作序列。

在 Hand Query 的[默认配置](dexmani_policy/config/common/train.yaml)下，最后一帧观测与第一步待执行动作对齐，记作时刻 `t`。

| 阶段 | 长度 | 时间范围 |
| --- | --- | --- |
| 观测历史 | `n_obs_steps=2` | `t−1`、`t` |
| 训练动作标签 | `horizon=16` | `t−1` 至 `t+14` |
| 推理返回的动作 | `future_steps=15` | 跳过历史动作，返回 `t` 至 `t+14` |
| 本次执行的动作 | `n_action_steps=8` | 执行 `t` 至 `t+7`，在 `t+8` 重新规划 |

## 策略配方

用 `--config-name` 选择配方。标注「两者」的配方默认使用 DexManiSim，加 `env=dexjoco` 可切换数据路径、本体状态、动作表示和评测环境。各策略的输入见[观测字段表](data/README.md#各配方的观测)。

### 观测编码

在 DexManiSim 上比较观测表征时，可从 DP、DP3 和 CordViP 入手。三者共用[条件 U-Net](dexmani_policy/models/action/backbones/unet1d.py) 和[扩散解码器](dexmani_policy/models/action/denoising/diffusion.py)。Hand Query 与 SAR-HQ 则可以用来研究动作网络直接访问场景特征的作用。

| 配方 | 环境 | 观测编码 | 动作网络 | 生成方法 | 参考 |
| --- | --- | --- | --- | --- | --- |
| [`hand_query`](dexmani_policy/config/hand_query.yaml) | DexManiSim | 腕部和指尖查询场景，输出手部特征 | DiT-X | 流匹配 | — |
| [`sar_hq`](dexmani_policy/config/sar_hq.yaml) | DexManiSim | 每层查询手部特征，在指定层后再查询场景 | [双交叉注意力 DiT-X](dexmani_policy/models/action/backbones/dual_crossattn_ditx.py) | 流匹配 | — |
| [`dp`](dexmani_policy/config/dp.yaml) | 两者 | RGB 与本体状态 | 条件 U-Net | 扩散 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) |
| [`dp3`](dexmani_policy/config/dp3.yaml) | 两者 | XYZ 点云与本体状态 | 条件 U-Net | 扩散 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [`cordvip`](dexmani_policy/config/cordvip.yaml) | DexManiSim | 手部点云、物体点云与关节状态 | 条件 U-Net | 扩散 | [CordViP](https://github.com/xuanxuanzzzii/cordvip) |
| [`maniflow`](dexmani_policy/config/maniflow.yaml) | 两者 | XYZRGB 逐点特征与本体状态 | 双时间条件 DiT-X | [流匹配与一致性训练](dexmani_policy/models/action/denoising/consistency_flow.py) | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) |

### RGB 与点云融合下的动作生成

以下策略的[融合编码器](dexmani_policy/models/obs/fusion/rgb_point.py)都利用相机标定将图像特征与局部点云对齐，再融合本体状态。比较动作表示时，可在 DexJoCo 上以 FlowMatch 为基线，对照 DQ-RISE 的手姿码本和两种时序 VAE。

| 配方 | 环境 | 表示方式 | 动作网络 | 生成方法 | 参考 |
| --- | --- | --- | --- | --- | --- |
| [`flowmatch`](dexmani_policy/config/flowmatch.yaml) | 两者 | 直接生成臂手动作 | DiT-X | 流匹配 | [Flow Matching](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/config/sat.yaml) | 两者 | 每个动作维度的整段轨迹对应一个 token | [SAT](dexmani_policy/models/action/backbones/sat.py) | 流匹配 | [SAT](https://github.com/XiaohanLei/SAT) |
| [`hantoken`](dexmani_policy/config/hantoken.yaml) | DexJoCo | 分开编码腕部和手指状态 | [HanToken](dexmani_policy/policies/hantoken.py) | 一次回归 32 步 | [HanToken](https://aus.bot/research/hantoken/) |
| [`dqrise`](dexmani_policy/config/dqrise.yaml) | 两者 | 手臂动作与手姿在码本中的连续排序值 | DiT-X | 流匹配 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| [`cola_flow`](dexmani_policy/config/cola_flow.yaml) | DexJoCo | 无条件时序 VAE 压缩动作段 | DiT-X | 潜空间流匹配 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) |
| [`ldp_flow`](dexmani_policy/config/ldp_flow.yaml) | DexJoCo | 时序 VAE 以点云和本体状态为条件 | DiT-X | 潜空间流匹配 | [LDP](https://arxiv.org/abs/2606.08657) |

## 安装与数据准备

以下命令在仓库根目录执行。先在 Python 3.10 环境中安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再安装项目依赖。

```bash
python -m pip install -r requirements.txt -e .
```

Hand Query、FlowMatch 等使用最远点采样和近邻分组的策略还需单独安装与 PyTorch、CUDA 匹配的 PyTorch3D。按[数据说明](data/README.md)准备任务的 Zarr 示教和视觉权重。离线训练无需模拟器，闭环评测时再安装对应环境。

## 训练

以下示例任选其一。`task_name` 选择任务，`hydra.run.dir` 指定新的实验目录，后续命令沿用这个 `RUN`。训练命令末尾加 `--cfg job` 可预览配置。首次试跑可加 `+max_updates=5`，按完整学习率计划更新 5 次后保存断点并退出。

### DexManiSim 上的 Hand Query

从 `robot_data/dexmani_sim/pour.zarr` 选取最多 100 条示教，训练 50,000 步。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 training.total_steps=50000 hydra.run.dir="$RUN"
```

### DexJoCo 上的 FlowMatch

从 `robot_data/dexjoco/water_plant.zarr` 读取示教，使用默认的 DINOv2-Small 图像编码器。

```bash
./scripts/download_pretrained.sh dinov2
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch env=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 断点续训

`$RUN/config.yaml` 记录实际配置，`metrics.jsonl` 记录损失和学习率，`checkpoints/latest.pt` 用于续训、评测和部署。沿用上面的 `RUN`，可从最近一次保存的更新继续训练。

```bash
python -m dexmani_policy.resume --run "$RUN"
```

[续训](dexmani_policy/resume.py)恢复模型、优化器和训练进度。可用 `--total-steps` 调整包含已完成步数在内的总更新次数。

## 两阶段训练

DQ-RISE 需要手姿码本，CoLA-Flow 和 LDP-Flow 需要动作 VAE。CordViP 可从头训练，也可用接触和关节预测任务[预训练编码器](dexmani_policy/training/pretrain/obs/cordvip.py)。两个阶段都用 `dexmani_policy.train`，预训练产物写入 `PRE`，主策略的训练结果写入 `RUN`。

| 主策略 | 第一阶段配方 | 第二阶段加载参数 |
| --- | --- | --- |
| `dqrise` · XHand | [`pretrain/vqvae`](dexmani_policy/config/pretrain/vqvae.yaml) 或 [`pretrain/vqvae_xhand`](dexmani_policy/config/pretrain/vqvae_xhand.yaml) | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro | [`pretrain/vqvae_allegro`](dexmani_policy/config/pretrain/vqvae_allegro.yaml) | `env=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | [`pretrain/temporal_vae`](dexmani_policy/config/pretrain/temporal_vae.yaml) | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `ldp_flow` | [`pretrain/conditional_temporal_vae`](dexmani_policy/config/pretrain/conditional_temporal_vae.yaml) | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip`（可选） | 先[生成接触标签](data/README.md#cordvip-接触标签)，再运行 [`pretrain/cordvip`](dexmani_policy/config/pretrain/cordvip.yaml) | `initialization.encoder="$PRE/encoder.pt"` |

### DQ-RISE 的示教预算

[手姿码本](dexmani_policy/training/pretrain/hand_codec/codebook.py)的拟合和选模都要计入训练预算。`pretrain/vqvae` 和 `pretrain/vqvae_allegro` 导出最后一轮的码本。`pretrain/vqvae_xhand` 默认留出 10 条示教，选择关节角平均绝对误差最小的码本。

以 100 条示教为例，两个阶段使用相同的 `dataset.seed`。第一阶段在 `pretrain/vqvae_xhand` 中设 `dataset.max_train_episodes=90`，用打乱后的前 90 条拟合、接下来的 10 条选模。第二阶段在 `dqrise` 中设 `dataset.max_train_episodes=100`，用这 100 条训练主策略。

VQ-VAE 按轮训练，试跑用 `training.num_epochs=1`，断点仅供导出码本。

### CoLA-Flow 的两阶段示例

第一阶段用臂手动作段训练[时序 VAE](dexmani_policy/models/action/hand_codec/temporal_vae.py)。第二阶段冻结 VAE，根据观测预测动作潜变量，再解码为动作。两个阶段使用相同的任务、训练示教和时间窗口。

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

将 `RUN` 设为本地训练或[从服务器取回](SSH服务器训练部署.md#取回结果并在本地评测)的主策略实验目录。[评测入口](dexmani_policy/evaluate.py)从 `checkpoints/latest.pt` 恢复策略和环境配置，训练启用指数移动平均（EMA）时默认使用 EMA 权重。

### 运行评测

按训练环境选择一组命令。以下假设模拟器仓库与本项目在同一父目录，安装命令只需执行一次。

**DexManiSim** 在每个评测种子下从任务场景池中无放回抽样。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo** 使用 `rand_obj` 设置，每回合重置物体布局。在 Conda 的 `policy` 环境中安装并运行。

```bash
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

[评测器](dexmani_policy/evaluation/evaluator.py)默认用种子 0、1、2 各运行 50 回合，将评测参数、逐回合结果和统计指标写入 `$RUN/eval/<评测目录>/result_details.json`。

- `--action-steps` 控制每次重新规划前执行多少步动作。
- `--inference-steps` 控制扩散或流匹配模型生成一段动作所用的采样步数。DP、DP3 和 CordViP 默认用 10 步 DDIM，评测时加 `--sampler ddpm` 即可用同一断点对比 DDPM。

### 回放单个回合

评测时加 `--save-replay` 记录初始条件和实际执行的动作。以下示例评测一个 DexManiSim 回合，再[回放](dexmani_policy/replay_eval.py)并将 RGB、深度和点云导出到 `$EVAL/exports/`。请使用新的评测目录。

```bash
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

在 DexJoCo 上，给这两条 `python` 命令都加上 `bash ../dexjoco/scripts/run_policy.sh` 前缀。

## 批量消融与结果汇总

以 Hand Query 的触觉消融为例。固定 `dataset.seed` 保持示教划分一致，分别用三个 `training.seed` 训练有触觉和无触觉的模型，共 6 次训练。对每个模型使用相同的评测种子和回合数。

```bash
ROOT=experiments/pour_tactile/run01
python -m dexmani_policy.train -m --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 dataset.seed=42 training.seed=0,1,2 \
  training.total_steps=50000 policy.encoder.use_tactile=true,false \
  hydra.sweep.dir="$ROOT" \
  'hydra.sweep.subdir=tactile_${policy.encoder.use_tactile}/seed_${training.seed}'

for run in "$ROOT"/tactile_*/seed_*; do
    python -m dexmani_policy.evaluate "$run" --output-dir "$run/eval/paper"
done
./scripts/summarize.sh "$ROOT" --eval paper --by policy.encoder.use_tactile > "$ROOT/results.csv"
```

| 统计范围 | 结果与含义 |
| --- | --- |
| 单个模型，跨评测种子 | `eval/paper/result_details.json` 中的 `success_rate_mean` 和 `success_rate_std` 是成功率均值和样本标准差。`avg_steps` 是成功回合首次满足成功条件的平均步数，`avg_steps_all` 是所有回合实际执行的平均步数 |
| 同一组模型，跨训练种子 | [汇总程序](dexmani_policy/evaluation/summarize.py)对各模型的平均成功率等权求平均，输出 `success_pct`（百分数）和 `train_std_pp`（样本标准差，单位为百分点） |

`--by` 可按训练配置或实际评测参数分组。例如，比较采样器和采样步数时用 `--by protocol.sampler protocol.inference_steps`。

## 部署

从 [`dexmani_policy.deployment`](dexmani_policy/deployment.py) 导入 `load_policy`，用 `policy = load_policy(run_dir)` 加载实验目录或断点。仿真和真机共用以下推理流程，示例见 [EpisodeRunner](dexmani_policy/evaluation/runners/base.py)。

1. 每回合先调用 `policy.reset_episode(seed=episode_seed)`。按 `policy.info.observation_fields` 收集最近 `n_obs_steps` 帧原始观测，开始时用首帧补齐。
2. 将各字段按时间堆叠成字典 `history`。`policy.predict(history)` 返回形状为 `[future_steps, control_action_dim]` 的物理动作。
3. 按 `control_dt_s` 的周期执行前 `n_action_steps` 步，用最新的观测历史再次预测。真机执行前核对动作模式、坐标系、单位、关节顺序和控制周期。

## 扩展策略

**改实验参数**时优先用 Hydra 覆盖。长期复用的变体可以单独写一份 YAML，仍指向原来的 `policy._target_`。

**新增算法**时，在 `policies/<name>.py` 中声明 `supported_action_keys`，组装 `obs_encoder` 和 `action_decoder`。根据动作生成方式选择接口。

- 直接回归策略继承 `BasePolicy`，实现 `compute_loss` 和 `predict_action`，见 [HanToken](dexmani_policy/policies/hantoken.py)。
- 扩散和流匹配策略继承 `DenoisingPolicy`，实现 `compute_loss` 并复用[序列采样](dexmani_policy/models/action/sequence.py)，见 [FlowMatch](dexmani_policy/policies/flowmatch.py)。使用特殊动作表示时可覆盖 `decode_actions`，见 [DQ-RISE](dexmani_policy/policies/dqrise.py)。

参考 [FlowMatch 配方](dexmani_policy/config/flowmatch.yaml)，在 `config/<name>.yaml` 中设置 `policy_name` 和 `policy._target_`，声明观测字段、归一化方式与模型参数。[训练和部署](dexmani_policy/models/build.py)按配置构建策略，无需注册。

策略专用逻辑留在自己的文件中，共用网络和算法放在 `models/`。**移除策略**时删除策略文件和指向它的配方，保留其他策略仍在使用的模块。
