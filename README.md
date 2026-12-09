# DexMani Policy

DexMani Policy 从仿真或真机示教学习灵巧手操作策略，并在 DexManiSim 和 DexJoCo 中做闭环评测。不同策略共用数据读取、训练和评测入口，便于在同一任务上比较观测模态、动作表示和学习目标。

## 整体架构

每次训练选择一份 Hydra 策略配置。数据集在单个示教回合内采样长度为 `horizon` 的窗口，策略根据前 `n_obs_steps` 帧观测学习预测动作序列。闭环评测时，环境默认执行其中的 `n_action_steps` 步，再用最新观测预测下一段动作。

| 模块 | 职责 |
| --- | --- |
| [configs](dexmani_policy/configs) | 每个策略配方指定观测字段、序列长度、模型和学习目标。公共训练设置在 `common.yaml`，仿真环境配置在 `eval/`。 |
| [datasets](dexmani_policy/datasets) | 读取 Zarr 示教，按回合划分数据并在回合内采样时间窗口，提供配方所需的观测、动作和辅助监督。 |
| [agents](dexmani_policy/agents) | `policies/` 把观测编码器（`obs_encoder/`）和动作解码器（`action_decoders/`）组合为策略，并定义训练损失。部分策略还通过 `hand_prior/` 表示手姿。 |
| [training](dexmani_policy/training) | 根据配方构建数据集和策略，拟合归一化参数，优化模型并保存 checkpoint。`pretrain/` 提供观测编码器和手姿码本的独立训练入口。 |
| [evaluation](dexmani_policy/evaluation) 与 [env_runner](dexmani_policy/env_runner) | 前者组织评测分组、成功率统计和回放记录，后者与对应仿真器交互，执行动作并收集结果。 |
| [deployment.py](dexmani_policy/deployment.py) | 提供推理接口 `load_policy()`。从实验目录或 checkpoint 恢复策略后，调用 `predict()` 可将观测窗口转换为物理单位的动作序列。 |

## 安装与数据准备

以下命令在仓库根目录运行。脚本使用名为 `policy` 的 Conda 环境。

```bash
conda create -n policy python=3.10
conda activate policy
```

先安装与本机 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1。使用点云采样的配方还需安装匹配的 PyTorch3D。然后安装项目依赖。

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

将导出的任务示教放到 `robot_data/<来源>/<任务>.zarr`。运行闭环评测时，还需在 `policy` 环境安装对应仿真器，DexManiSim 还需准备任务的评测种子池。数据目录、导出入口和各配方的权重需求见[数据与预训练权重](data/README.md)。

## 训练与续训

**DexManiSim** 默认使用关节动作。下面用 DP3 在 `multi_grasp` 上训练，显式设置实验目录，供后续评测和续训使用。

```bash
RUN="experiments/train/dp3/multi_grasp/$(date +%Y-%m-%d_%H-%M-%S)_seed42"
bash scripts/training/train.sh dp3 task_name=multi_grasp training.seed=42 hydra.run.dir="$RUN"
```

**DexJoCo** 支持 `dp`、`dp3` 和 `flowmatch`。加上 `+eval=dexjoco_env` 会同时切换示教路径、机器人状态字段、末端动作表示和评测环境。下面用 FlowMatch 在 `water_plant` 上训练。

```bash
bash scripts/utils/download_pretrained.sh dinov2
RUN="experiments/train/flowmatch/water_plant/$(date +%Y-%m-%d_%H-%M-%S)_seed42"
bash scripts/training/train.sh flowmatch +eval=dexjoco_env task_name=water_plant \
  training.seed=42 hydra.run.dir="$RUN"
```

每次新训练使用独立的实验目录。`config.yaml` 保存生效配置和代码版本信息，`metrics.jsonl` 记录训练指标，`checkpoints/latest.pt` 指向最近保存的训练状态。中断后，在同一个 `policy` 环境中运行 `python -m dexmani_policy.training.resume --run "$RUN"` 即可续训。远端运行、停止和取回实验的步骤见 [SSH 服务器训练部署](SSH服务器训练部署.md)。

## 闭环评测与回放

两种仿真器共用评测入口，按 checkpoint 的配置选择环境。默认评测最近一次 checkpoint 的 EMA 权重，也可用 `--checkpoint checkpoints/step_00050000.pt` 指定历史权重。训练时关闭了 EMA 的实验使用 `--weights raw`。

```bash
# 用两个回合检查策略与环境是否正常交互
bash scripts/eval/evaluate.sh "$RUN" --eval-seeds 0 --episodes-per-seed 2

# 按正式协议评测
bash scripts/eval/evaluate.sh "$RUN"
```

正式协议评测 0、1、2 三组，每组 50 个回合，报告三组成功率的**均值 ± 样本标准差**。DexManiSim 将固定的场景种子池打乱后分成互不重叠的组，各策略在相同组号上遇到相同场景。DexJoCo 用每组的种子初始化环境，默认使用 `rand_obj`，加 `--randomize` 可切换到 `rand_full` 视觉随机化。比较策略时保持评测组、随机化条件、控制频率、推理步数和动作执行步数一致。

评测结束后，终端会打印 `result_details.json` 的路径。文件包含逐组和逐回合结果，同目录的 `replay/` 保存实际执行的动作。评测时加 `--video` 可直接录像。要单独分析某个回合，可用同一版本的仿真器回放并导出 RGB、深度和点云。将下例的 `<eval_id>` 替换为实际评测目录名。

```bash
EVAL="$RUN/eval/<eval_id>"
MUJOCO_GL=egl python -m dexmani_policy.replay_eval \
  --eval-dir "$EVAL" --eval-seed 0 --episode-index 0 --modalities rgb depth point_cloud
```

## 策略配方

下表中的配方名可直接传给 `scripts/training/train.sh`。配置文件列出各配方的完整观测字段和训练参数。

| 配方 | 主要区别 | 方法来源 |
| --- | --- | --- |
| [dp](dexmani_policy/configs/dp.yaml) | 从 RGB 和机器人状态预测扩散动作序列 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) |
| [dp3](dexmani_policy/configs/dp3.yaml) | 从 XYZ 点云和机器人状态预测扩散动作序列 | [3D Diffusion Policy](https://arxiv.org/abs/2403.03954) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 融合图像与点云特征，用流匹配生成动作，可选手臂与手部分解 | [DeCAL 动作分解](https://arxiv.org/abs/2609.09119) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 在流匹配之外加入一致性训练 | [ManiFlow](https://arxiv.org/abs/2509.01819) |
| [r3d](dexmani_policy/configs/r3d.yaml) | 使用预训练的 Uni3D 编码场景点云 | [R3D](https://arxiv.org/abs/2604.15281) |
| [sat](dexmani_policy/configs/sat.yaml) | 融合 RGB、点云和关节状态，用 Rectified Flow 预测 xArm7 与 XHand 的关节动作，默认 6 层 × 768 维 | [SAT](https://arxiv.org/abs/2603.03960) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 联合预测连续手臂动作和码本中的离散手姿 | [DQ-RISE](https://arxiv.org/abs/2509.17450) |
| [dexlatent](dexmani_policy/configs/dexlatent.yaml) | 在预训练的 XHand 连续手姿空间中预测手部动作 | [DexLatent](https://github.com/EmptyBlueBox/DexLatent) |
| [afro](dexmani_policy/configs/afro.yaml) | 从示教中预训练场景动力学表征 | [AFRO](https://arxiv.org/abs/2512.00074) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | 通过手与物体的接触和协调关系预训练观测编码器 | [CordViP](https://arxiv.org/abs/2502.08449) |
| [adaptac](dexmani_policy/configs/adaptac.yaml) | 预测未来的指尖接触力，并用它引导动作生成 | [AdapTac](https://arxiv.org/abs/2505.13982) |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | 用腕部、指尖位置和触觉力查询场景点云 | 本仓库 |
| [hand_query_foresight](dexmani_policy/configs/hand_query_foresight.yaml) | 在 Hand Query 上加入辅助目标，根据专家动作预测未来特征，与 EMA 编码器的目标对齐 | 本仓库 |
