# DexMani Policy

用仿真或真机示教训练灵巧操作策略，在 DexManiSim 和 DexJoCo 中做闭环评测。项目支持在同一任务上比较观测编码、动作表示和生成方法，仿真与真机共用推理接口。

[数据与权重](data/README.md) · [本地训练](#训练) · [服务器训练](SSH服务器训练部署.md) · [评测与回放](#闭环评测与回放) · [策略配方](#策略配方) · [两阶段训练](#两阶段训练) · [消融实验](#批量消融与结果汇总)

## 整体架构

[策略](dexmani_policy/policy/base_policy.py)把最近几帧观测映射为一段动作。训练时，`compute_loss` 用示教动作计算损失。闭环执行时，`predict_action` 生成从当前时刻开始的动作序列。机器人执行前几步后，策略根据新观测重新规划。

| 环节 | 核心模块 | 职责 |
| --- | --- | --- |
| 组装实验 | [config/](dexmani_policy/config) · [train.py](dexmani_policy/train.py) | Hydra 组合策略、环境和视觉配方，确定数据来源、模型和训练计划 |
| 采样示教 | [DemonstrationDataset](dexmani_policy/dataset/demonstration_dataset.py) · [SequenceDataset](dexmani_policy/dataset/sequence_dataset.py) | 按原始示教划分数据，在回合内对齐观测历史和动作窗口 |
| 编码观测 | [model/vision/](dexmani_policy/model/vision) | 从图像、点云和机器人状态提取特征，按策略需要融合多种观测 |
| 生成动作 | [policy/](dexmani_policy/policy) · [model/](dexmani_policy/model) | 组合观测编码器与动作模型，定义训练目标、采样方式和[动作表示](dexmani_policy/model/action) |
| 更新参数 | [Trainer](dexmani_policy/training/trainer.py) · [预训练](dexmani_policy/training/pretrain) | 更新模型参数，按配置维护指数移动平均（EMA）权重，保存断点和预训练产物 |
| 闭环评测 | [deployment.py](dexmani_policy/deployment.py) · [env_runner/](dexmani_policy/env_runner) · [evaluation/](dexmani_policy/evaluation) | 恢复策略、滚动更新观测、执行动作并统计任务成功率 |

以 **Hand Query** 为例，模型根据腕部位姿和五个指尖的位置查询场景点云，触觉力只调制对应指尖的查询。[DiT-X](dexmani_policy/model/ditx.py) 以这些特征为条件预测速度场。[流匹配模型](dexmani_policy/model/flow_matching.py)在推理时沿速度场积分，将噪声逐步变成动作序列。

| Hand Query 的[默认窗口](dexmani_policy/config/base/policy.yaml) | 以当前时刻 `t` 为基准 |
| --- | --- |
| 观测 `n_obs_steps=2` | 输入 `t−1` 和 `t` 两帧 |
| 训练 `horizon=16` | 动作标签覆盖 `t−1` 至 `t+14` |
| 推理 `future_steps=15` | 跳过 `t−1`，返回 `t` 至 `t+14` 的动作 |
| 执行 `n_action_steps=8` | 执行 `t` 至 `t+7`，在 `t+8` 重新规划 |

## 安装与数据准备

以下命令均在仓库根目录执行。先在 Python 3.10 环境中安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再安装项目。

```bash
python -m pip install -r requirements.txt -e .
```

Hand Query 等使用最远点采样或近邻分组的策略还需要匹配的 PyTorch3D。按[数据说明](data/README.md)准备任务的 Zarr 示教和所需视觉权重。离线训练无需安装模拟器，闭环评测时再安装对应环境。

## 训练

`--config-name` 选择[策略配方](#策略配方)，`task_name` 选择任务，`hydra.run.dir` 指定新实验目录。下面两个例子任选其一，后续命令沿用该实验的 `RUN`。训练命令末尾加 `--cfg job` 可预览配置。

### DexManiSim 上的 Hand Query

从 `robot_data/dexmani_sim/pour.zarr` 选取最多 100 条示教，更新模型参数 50,000 次。

```bash
RUN=experiments/hand_query/pour/run01
python -m dexmani_policy.train --config-name=hand_query task_name=pour \
  dataset.max_train_episodes=100 training.total_steps=50000 hydra.run.dir="$RUN"
```

### DexJoCo 上的 FlowMatch

`env=dexjoco` 同时切换数据路径、动作表示和评测环境。此例使用 `robot_data/dexjoco/water_plant.zarr`，通过相机标定把 DINOv2 图像特征与局部点云对齐。

```bash
./scripts/download_pretrained.sh
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch env=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

### 断点续训

首次试跑可在训练命令末尾加 `+max_updates=5`，更新 5 次后保存并退出，保留完整学习率计划。实验目录里的 `config.yaml` 记录实际配置，`metrics.jsonl` 记录损失和学习率，`checkpoints/latest.pt` 用于续训和评测。

```bash
python -m dexmani_policy.resume --run "$RUN"
```

[续训入口](dexmani_policy/resume.py)从断点恢复模型、优化器和训练进度。`--total-steps` 指定包含已完成步数的总更新次数。

## 闭环评测与回放

[评测入口](dexmani_policy/evaluate.py)从 `$RUN/checkpoints/latest.pt` 恢复训练时的策略和环境配置。启用 EMA 训练时，默认用 EMA 权重评测。`RUN` 也可以是[从服务器取回的实验目录](SSH服务器训练部署.md#取回结果并在本地评测)。

### 运行评测

按训练环境选择下面一组命令。假设模拟器仓库与本项目位于同一父目录，安装命令只需执行一次。

**DexManiSim** 在每个评测种子下从任务场景池中无放回抽样。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo** 使用 `rand_obj` 设置，每回合重置物体布局。在 Conda 的 `policy` 环境中安装模拟器。

```bash
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

[默认协议](dexmani_policy/evaluation/protocol.py)用评测种子 0、1、2 各运行 50 回合。对比扩散或流匹配策略时，`--inference-steps` 控制生成一段动作的采样步数，`--action-steps` 控制重新规划前执行多少步动作。

`$RUN/eval/<评测目录>/result_details.json` 保存评测参数、逐回合结果和汇总指标。

- `success_rate_mean` 和 `success_rate_std` 是同一个模型在各评测种子下成功率的均值和样本标准差。
- `avg_steps` 统计成功回合首次满足成功条件的平均步数。`avg_steps_all` 统计所有回合实际执行的平均步数。

### 回放单个回合

评测时加 `--save-replay` 保存回合初始化信息和执行过的动作。以下示例记录一个 DexManiSim 回合，再[回放](dexmani_policy/replay_eval.py)并按任务提供的相机视角导出 RGB、深度和点云到 `$EVAL/exports/`。`EVAL` 须指向新目录或空目录。

```bash
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

在 DexJoCo 上，给这两条 `python` 命令都加上 `bash ../dexjoco/scripts/run_policy.sh` 前缀。

## 策略配方

表中配方名可直接传给 `--config-name`。标注「两者」的配方默认用 DexManiSim，切换到 DexJoCo 时加 `env=dexjoco`。只支持一个环境的配方已选好对应环境。各配方所需的输入见[观测字段表](data/README.md#各配方的观测)。

| 配方 | 环境 | 核心方法 | 实现或参考 |
| --- | --- | --- | --- |
| [`hand_query`](dexmani_policy/config/hand_query.yaml) | DexManiSim | 以腕部和指尖查询局部几何，用触觉力调制指尖特征 | [Hand Query](dexmani_policy/policy/hand_query_policy.py) |
| [`sar_hq`](dexmani_policy/config/sar_hq.yaml) | DexManiSim | 在 Hand Query 基础上让动作 token 直接检索场景特征 | [SAR-HQ](dexmani_policy/policy/sar_hq_policy.py) |
| [`dp`](dexmani_policy/config/dp.yaml) | 两者 | 以 RGB 和本体状态为条件生成动作序列 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) |
| [`dp3`](dexmani_policy/config/dp3.yaml) | 两者 | 将 DP 的图像输入换成 XYZ 点云 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [`cordvip`](dexmani_policy/config/cordvip.yaml) | DexManiSim | 用[手部与物体点云](dexmani_policy/model/vision/cordvip_encoder.py)建模交互，可选用接触预测和臂手协同任务预训练编码器 | [CordViP](https://github.com/xuanxuanzzzii/cordvip) |
| [`maniflow`](dexmani_policy/config/maniflow.yaml) | 两者 | 用 XYZRGB 与本体状态做[流匹配和一致性训练](dexmani_policy/policy/maniflow_policy.py)，由 EMA 教师提供一致性目标 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) |
| [`flowmatch`](dexmani_policy/config/flowmatch.yaml) | 两者 | [融合 RGB 与点云](dexmani_policy/model/vision/rgb_point_encoder.py)，用 DiT-X 预测速度场 | [Flow Matching](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/config/sat.yaml) | 两者 | 把每个动作维度的整段轨迹编码成一个 token，[建模维度间的关系](dexmani_policy/policy/sat_policy.py) | [SAT](https://github.com/XiaohanLei/SAT) |
| [`hantoken`](dexmani_policy/config/hantoken.yaml) | DexJoCo | 从当前手腕和手指状态构造查询，[一次预测 32 步动作](dexmani_policy/policy/hantoken_policy.py) | [HanToken](https://aus.bot/research/hantoken/) |
| [`dqrise`](dexmani_policy/config/dqrise.yaml) | 两者 | 联合生成手臂动作和手姿排序值，[查码本还原手指目标](dexmani_policy/policy/dqrise_policy.py) | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| [`cola_flow`](dexmani_policy/config/cola_flow.yaml) | DexJoCo | 用时序 VAE 压缩动作段，在潜空间学习流匹配 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) |
| [`ldp_flow`](dexmani_policy/config/ldp_flow.yaml) | DexJoCo | 在时序 VAE 编码器中加入点云与本体状态条件 | [LDP](https://arxiv.org/abs/2606.08657) |

比较感知方式时，DP、DP3 和 CordViP 共用[条件 U-Net](dexmani_policy/model/conditional_unet1d.py) 与 [DDIM](dexmani_policy/model/ddim.py)。比较动作表示时，可用 FlowMatch 作基线，对照 DQ-RISE 的[手姿码本](dexmani_policy/model/action/codebook.py)和 CoLA-Flow、LDP-Flow 的[潜空间策略](dexmani_policy/policy/latent_flow_policy.py)。

## 两阶段训练

两个阶段都使用 `dexmani_policy.train`，分别指定实验目录。第一阶段产物保存在 `$PRE`，第二阶段通过对应的 `initialization` 参数加载。

| 主策略 | 第一阶段配方 | 主策略加载参数 |
| --- | --- | --- |
| `dqrise` · XHand | [`pretrain/vqvae`](dexmani_policy/config/pretrain/vqvae.yaml) 或 [`pretrain/vqvae_xhand`](dexmani_policy/config/pretrain/vqvae_xhand.yaml) | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro（`env=dexjoco`） | [`pretrain/vqvae_allegro`](dexmani_policy/config/pretrain/vqvae_allegro.yaml) | `initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | [`pretrain/temporal_vae`](dexmani_policy/config/pretrain/temporal_vae.yaml) | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `ldp_flow` | [`pretrain/conditional_temporal_vae`](dexmani_policy/config/pretrain/conditional_temporal_vae.yaml) | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip`（可选） | [`pretrain/cordvip`](dexmani_policy/config/pretrain/cordvip.yaml)，先[生成接触标签](data/README.md#cordvip-接触标签) | `initialization.encoder="$PRE/encoder.pt"` |

### DQ-RISE 手姿码本

根据灵巧手型号选择配方，使用 [VQ-VAE](dexmani_policy/training/pretrain/vqvae.py) 学习手姿码本。`pretrain/vqvae` 和 `pretrain/vqvae_allegro` 导出最后一轮的码本。`pretrain/vqvae_xhand` 选择留出示教上关节角平均绝对误差最小的码本。用于拟合和选模的示教都计入训练预算，须与主策略的留出集隔离。

VQ-VAE 按 epoch 训练，试跑用 `training.num_epochs=1`。断点仅用于导出码本。

### CoLA-Flow 与 LDP-Flow

以 DexJoCo 上的 CoLA-Flow 为例，第一阶段用动作序列训练[时序 VAE](dexmani_policy/model/action/temporal_vae.py)。第二阶段冻结 VAE，根据观测预测动作潜变量，再解码为物理动作。CoLA-Flow 与 LDP-Flow 都要求前后两阶段使用相同的任务、训练示教和时间窗口。

```bash
./scripts/download_pretrained.sh
PRE=experiments/pretrain/temporal_vae/water_plant/run01
python -m dexmani_policy.train --config-name=pretrain/temporal_vae \
  task_name=water_plant hydra.run.dir="$PRE"

RUN=experiments/cola_flow/water_plant/run01
python -m dexmani_policy.train --config-name=cola_flow task_name=water_plant \
  initialization.action_vae="$PRE/checkpoints/latest.pt" hydra.run.dir="$RUN"
```

## 批量消融与结果汇总

以触觉消融为例，保持示教集合和评测协议一致，只切换 `policy.encoder.use_tactile`。`dataset.seed` 固定数据划分，`training.seed` 控制独立训练的随机性。下面用三个种子分别训练有触觉和无触觉的 Hand Query，共 6 次训练。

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

[汇总程序](dexmani_policy/evaluation/summarize.py)从各次实验的 `eval/paper/` 读取结果，按任务、策略和 `--by` 指定的变量分组。每个训练种子对应一个模型，先计算该模型在各评测种子上的平均成功率，再跨模型汇总。

- `success_pct` 是组内模型的平均成功率，以百分数表示。`train_std_pp` 是不同训练种子间的样本标准差，单位为百分点，单个训练种子时留空。
- `avg_steps` 对有成功回合的模型取平均，每个模型权重相同。

## 部署

从 [`dexmani_policy.deployment`](dexmani_policy/deployment.py) 导入 `load_policy`，用 `policy = load_policy(run_dir)` 加载实验目录或断点。每个回合开始时调用 `policy.reset_episode(seed=episode_seed)`。按 `policy.info.observation_fields` 收集最近 `n_obs_steps` 帧，初始历史用首帧补齐。

`policy.predict(history)` 返回形状为 `[future_steps, control_action_dim]` 的物理动作。按 `control_dt_s` 的周期执行前 `n_action_steps` 步并更新历史，完整流程见 [EpisodeRunner](dexmani_policy/env_runner/rollout.py)。真机执行前核对动作模式、坐标系、单位、关节顺序和控制周期。

## 扩展策略

[SARHQPolicy](dexmani_policy/policy/sar_hq_policy.py) 在 Hand Query 的动作网络中加入场景检索。[`sar_hq.yaml`](dexmani_policy/config/sar_hq.yaml) 继承原配方，用 `policy._target_` 指向新类，只补充检索层的参数。按这个方式做模型变体，可以复用数据加载、训练循环和评测流程。

### 脚本约定

[`scripts/`](scripts/) **只存放可执行的 Bash 脚本（`.sh`）**。禁止在该目录新增 `.py` 文件或将已有的 `.sh` 入口改成 `.py`。Python 计算逻辑放在 `dexmani_policy/` 对应模块中，由 `.sh` 通过 `python -m` 调用，参见 [`summarize.sh`](scripts/summarize.sh)。
