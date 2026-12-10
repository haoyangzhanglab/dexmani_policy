# DexMani Policy

DexMani Policy 是面向 RAL/IROS 论文的个人研究代码库，从仿真和真机示教中学习灵巧手操作策略，在 DexManiSim 和 DexJoCo 中进行闭环评测。

## 整体架构

| 模块 | 职责 |
| --- | --- |
| [configs](dexmani_policy/configs) | Hydra 配方定义观测字段、动作表示、时间窗口、模型和评测环境。 |
| [datasets](dexmani_policy/datasets) | 读取 Zarr 示教，按回合划分数据，并在单个回合内采样观测与动作窗口。 |
| [agents](dexmani_policy/agents) | `policies/` 组合观测编码器 `obs_encoder/` 与动作解码器 `action_decoders/`，并定义训练目标。`hand_prior/` 提供部分策略使用的手姿表示。 |
| [training](dexmani_policy/training) | 构建数据集和策略，拟合归一化参数，优化模型并保存 checkpoint。`pretrain/` 负责独立训练观测编码器和手姿码本。 |
| [evaluation](dexmani_policy/evaluation) 与 [env_runner](dexmani_policy/env_runner) | 前者组织评测分组、统计成功率并记录回放，后者连接仿真器、执行动作并收集观测。 |
| [deployment.py](dexmani_policy/deployment.py) | 提供仿真与真机共用的推理接口。`load_policy()` 恢复策略，`predict()` 根据观测历史输出物理单位的动作序列。 |

## 核心流程

### 安装与数据准备

训练和双仿真评测共用 Python 3.10 环境。准备好与 CUDA 匹配的 PyTorch、torchvision 和 PyTorch3D 后，将 `DexMani_Policy`、`DexMani_Sim` 和 `dexjoco` 放在同一父目录，在本仓库根目录安装依赖。[验证过的依赖版本](requirements.txt)

```bash
conda activate policy
python -m pip install -r requirements.txt -e . -e ../DexMani_Sim -e '../dexjoco/dexjoco[policy]'
python -m pip check
```

按任务和策略配方准备 Zarr 示教，部分配方还需要外部权重或从示教学得的编码器、码本。[数据与预训练权重](data/README.md)

### 训练

训练入口按 Hydra 配方读取示教。通过顶层 `task_name`、`zarr_path`、`action_key`、`horizon`、`n_obs_steps` 和 `n_action_steps` 设置数据和控制窗口。每个样本包含 `horizon` 步，策略根据窗口前 `n_obs_steps` 帧观测预测动作序列。点云通道数在具有 `agent.pc_dim` 的配方中从该键设置。`hand_query_foresight` 通过 `agent.foresight_enabled` 切换辅助损失，两组训练采用相同的窗口，未来监督的间隔由 `n_action_steps` 决定。

默认输出为 `experiments/<policy>/<task>/<run>/`。`config.yaml` 和 `metrics.jsonl` 保存生效配置与指标。训练默认每 20,000 次 optimizer update 保存 checkpoint，可用 `training.save_interval_steps` 修改。正常结束或收到 SIGINT/SIGTERM 时也会保存，`checkpoints/latest.pt` 指向最近一次保存的文件。同一实验目录一次只运行一个训练进程。

```bash
RUN=experiments/dp3/pick_apple_messy/example
python -m dexmani_policy.train --config-name=dp3 hydra.run.dir="$RUN"

python -m dexmani_policy.train --config-name=dp3 \
    initialization.policy="$RUN/checkpoints/latest.pt" training.seed=43

python -m dexmani_policy.training.resume --run "$RUN" --device cuda:0
python -m dexmani_policy.training.resume --run "$RUN" \
    --zarr-path /new/data/pick_apple_messy.zarr --device cuda:0
```

从头训练时按配方加载所需的预训练权重并拟合 Normalizer。`initialization.policy` 用兼容的动作表示和模型结构加载 checkpoint 的模型权重与 Normalizer，以当前 seed 和新的 Optimizer、Scheduler 从第 0 步开始。Resume 使用 checkpoint 中的生效配置，恢复模型、EMA、Optimizer、Scheduler、训练步数、采样位置和训练进程 RNG。Warm Start、Resume 和部署所需的模型参数与归一化状态已包含在 checkpoint 中。移动数据目录后可用 `--zarr-path` 指定新位置，保留原数据内容、回合顺序和划分。DexJoCo 续训也会校验训练数据的随机化分组。更换数据时使用 Warm Start。[本地训练入口](scripts/training/train.sh) · [远程训练与续训](SSH服务器训练部署.md)

### 闭环评测与回放

评测和部署默认根据 checkpoint 的 `training.use_ema` 选择 EMA 或原始权重，并使用 `agent.num_inference_steps` 设置采样步数。评测可用 `--weights ema`、`--weights raw` 和 `--inference-steps N` 覆盖。策略用最近 `n_obs_steps` 帧观测预测一段动作，环境默认执行其中的 `n_action_steps` 步，再用更新后的观测重新预测。[评测入口](scripts/eval/evaluate.sh)

默认评测 3 组，每组 50 个回合，报告各组成功率的均值与样本标准差。DexManiSim 用固定场景种子池划分评测组，DexJoCo 用各组的种子初始化环境。每完成一组就在 `eval/<eval_run>/result_details.json` 保存结果。进程中断时，当前组可能丢失。`--video` 与 `--save-replay` 分别开启视频和动作回放，可独立使用或同时开启。

在无显示器的环境运行 DexJoCo 时，先执行 `export MUJOCO_GL=egl`。

```bash
python -m dexmani_policy.evaluate "$RUN"
python -m dexmani_policy.evaluate "$RUN" --video
python -m dexmani_policy.evaluate "$RUN" --save-replay --output-dir "$RUN/eval/replay_example"
python -m dexmani_policy.replay_eval --eval-dir "$RUN/eval/replay_example" --eval-seed 0 --episode-index 0
```

Replay 使用当前模拟器重建场景并执行记录的动作，报告实际终止和成功结果。每个导出目录的 `metadata.json` 用 `frame_count`、`dt` 和 `keyframe_indices` 描述导出时间，帧 `i` 对应 `i * dt` 秒。相机内外参存于同一文件。连续 RGB 视频的相机外参按视频帧排列，其余外参按关键帧排列。深度 NPZ 保存深度、有效掩码、深度范围和对应帧时间。[回放入口](dexmani_policy/replay_eval.py)

## 策略配方

| 配方 | 核心区别 | 论文 | 官方代码仓库 |
| --- | --- | --- | --- |
| [dp](dexmani_policy/configs/dp.yaml) | 用 RGB 和机器人状态作为条件，通过扩散模型生成动作序列。 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) |
| [dp3](dexmani_policy/configs/dp3.yaml) | 用 XYZ 点云和机器人状态作为条件，通过扩散模型生成动作序列。 | [3D Diffusion Policy](https://arxiv.org/abs/2403.03954) | [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 本仓库的流匹配基线，融合 RGB 与点云特征。`agent.factorized=true` 时采用 DeCAL 的手臂与手部动作分解。 | [Flow Matching（基础方法）](https://arxiv.org/abs/2210.02747) · [DeCAL（动作分解）](https://arxiv.org/abs/2609.09119) | [flow_matching（方法库）](https://github.com/facebookresearch/flow_matching) · [DeCAL（动作分解）](https://github.com/AureleoPKU/DeCAL) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 结合流匹配与一致性训练生成动作。 | [ManiFlow](https://arxiv.org/abs/2509.01819) | [geyan21/ManiFlow_Policy](https://github.com/geyan21/ManiFlow_Policy) |
| [r3d](dexmani_policy/configs/r3d.yaml) | 用预训练的 Uni3D 编码场景点云。 | [R3D](https://arxiv.org/abs/2604.15281) | [Wushr-Lance/R3D-Policy](https://github.com/Wushr-Lance/R3D-Policy) |
| [sat](dexmani_policy/configs/sat.yaml) | 融合 RGB、点云和关节状态，用 Rectified Flow 预测 xArm7 与 XHand 的关节动作。 | [Structural Action Transformer](https://arxiv.org/abs/2603.03960) | [XiaohanLei/SAT](https://github.com/XiaohanLei/SAT) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 预测 7 维手臂动作和一个连续的手姿排序值，推理时将排序值量化为码本中的手姿。 | [Learning Dexterous Manipulation with Quantized Hand State](https://arxiv.org/abs/2509.17450) | [rise-policy/DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| [dexlatent](dexmani_policy/configs/dexlatent.yaml) | 采用 XL-VLA 的 DexLatent 手姿表示，在连续潜空间预测手部动作，同时预测手臂动作。 | [XL-VLA](https://arxiv.org/abs/2603.10158) | [EmptyBlueBox/DexLatent（手姿模型）](https://github.com/EmptyBlueBox/DexLatent) |
| [afro](dexmani_policy/configs/afro.yaml) | 从示教中学习场景动力学表征，预训练观测编码器。 | [Bootstrap Dynamic-Aware 3D Visual Representation](https://arxiv.org/abs/2512.00074) | [KolaKivy/AFRO](https://github.com/KolaKivy/AFRO) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | 通过手与物体的接触和协调关系预训练观测编码器。 | [CordViP](https://arxiv.org/abs/2502.08449) | [xuanxuanzzzii/cordvip](https://github.com/xuanxuanzzzii/cordvip) |
| [adaptac](dexmani_policy/configs/adaptac.yaml) | 根据指尖合力或逐触点力的历史预测未来触觉，再用预测结果引导动作生成。 | [Adaptive Visuo-Tactile Fusion with Predictive Force Attention](https://arxiv.org/abs/2505.13982) | [kingchou007/adaptac-dex](https://github.com/kingchou007/adaptac-dex) |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | 本仓库方法，用腕部位姿、指尖位置和触觉力查询场景点云。 | — | [本仓库实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
| [hand_query_foresight](dexmani_policy/configs/hand_query_foresight.yaml) | 本仓库的 Hand Query 扩展，训练时用专家动作预测未来特征，与 EMA 编码器的目标对齐。 | — | [本仓库实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
