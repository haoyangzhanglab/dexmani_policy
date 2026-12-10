# DexMani Policy

DexMani Policy 是面向 RAL/IROS 论文的灵巧操作策略学习研究代码库，从仿真和真机示教中学习机器人操作策略，并在 DexManiSim 和 DexJoCo 中进行闭环评测。

项目专注于观测表征、动作生成、几何与触觉交互建模及相关消融实验，采用简洁、直接、以算法为中心的实现，方便研究人员阅读、修改和验证新的研究方法。

项目范围限定于个人论文研究，数据集、运行环境和实验目录由研究人员自行管理。训练、续训、推理、评测及回放使用当前代码和文件格式。Checkpoint 保存模型与必要实验状态，独立于源码版本。

## 核心流程

### 安装与数据准备

用 Conda、venv 等准备 Python 3.10 环境，安装与 CUDA 匹配的 PyTorch、torchvision 和 PyTorch3D。将本仓库、`DexMani_Sim` 和 `dexjoco` 放在同一父目录，激活环境后从本仓库根目录安装依赖。[验证过的依赖版本](requirements.txt)

```bash
python -m pip install -r requirements.txt -e . -e ../DexMani_Sim -e '../dexjoco/dexjoco[policy]'
python -m pip check
```

按任务和策略配方准备 Zarr 示教，部分配方还需要外部权重或从示教学得的编码器、码本。[数据与预训练权重](data/README.md)

### 训练

从头训练按 Hydra 配方读取示教、加载所需预训练权重并拟合 Normalizer。用 `task_name`、`zarr_path` 和 `action_key` 选择任务、数据和动作字段。

```bash
RUN=experiments/hand_query/pick_apple_messy/example
python -m dexmani_policy.train --config-name=hand_query hydra.run.dir="$RUN"
```

实验默认写入 `experiments/<policy>/<task>/<run>/`，`config.yaml` 和 `metrics.jsonl` 记录生效配置与指标。默认每 20,000 次 optimizer update 保存 checkpoint，可用 `training.save_interval_steps` 调整。正常结束或收到 SIGINT/SIGTERM 时也会保存，`checkpoints/latest.pt` 指向最新 checkpoint。同一实验目录一次只运行一个训练进程。

Warm Start 在新目录加载 checkpoint 的原始模型权重和 Normalizer，以当前 seed 和新建的 Optimizer、Scheduler 从第 0 步训练。换用新示教时，模型结构须兼容，动作语义、归一化维度、观测处理和控制周期须与 checkpoint 匹配。

```bash
python -m dexmani_policy.train --config-name=hand_query \
    hydra.run.dir="${RUN}_warm" initialization.policy="$RUN/checkpoints/latest.pt" training.seed=43
```

Resume 恢复中断实验的生效配置、模型、EMA、Normalizer、Optimizer、Scheduler、步数、采样位置和 RNG。用 `--total-steps` 指定大于 checkpoint 步数的训练预算，学习率计划按新预算重算。示教搬迁时加 `--zarr-path /new/data/pick_apple_messy.zarr`，保留原数据内容、回合顺序和划分。DexJoCo 还会校验训练数据的随机化分组。

```bash
python -m dexmani_policy.training.resume --run "$RUN"
```

使用远程 GPU 时，先按需上传示教和权重。此后每次 `train` 都会同步本地源码并启动后台训练。[SSH 部署、续训与结果回传](SSH服务器训练部署.md)

```bash
bash scripts/remote.sh data robot_data/dexmani_sim/pick_apple_messy.zarr
GPU=2 bash scripts/remote.sh train hand_query pick_apple_messy
```

### 闭环评测与回放

评测和部署从 checkpoint 读取 `training.use_ema` 和 `agent.num_inference_steps`。评测可用 `--weights ema`、`--weights raw` 和 `--inference-steps N` 覆盖。策略用最近 `n_obs_steps` 帧观测预测动作，默认执行 `n_action_steps` 步后重新预测。

默认评测 3 组，每组 50 个回合，报告组成功率的均值和样本标准差。DexManiSim 从固定场景种子池分组，DexJoCo 用各组种子初始化环境。每组完成后将结果写入 `eval/<eval_run>/result_details.json`。

在无显示器的环境运行 DexJoCo 时，先执行 `export MUJOCO_GL=egl`。

常规评测运行 `python -m dexmani_policy.evaluate "$RUN"`。下面两条命令依次保存评测轨迹和导出回放。任一评测命令可加 `--video` 保存视频。评测和回放的 `--output-dir` 接受新目录或空目录。

```bash
EVAL_DIR="$RUN/eval/replay_example"
python -m dexmani_policy.evaluate "$RUN" --save-replay --output-dir "$EVAL_DIR"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

Replay 重建场景并执行记录的动作，报告实际终止和成功结果。`metadata.json` 保存时间轴和相机标定，帧 `i` 对应 `i * dt` 秒。外参随 RGB 视频逐帧保存，其他情况按关键帧保存。深度 NPZ 同时保存有效掩码、深度范围和帧时间。[回放入口](dexmani_policy/replay_eval.py)

## 修改研究方法

从所选配方的 `agent._target_` 找到策略实现。通过 `horizon`、`n_obs_steps` 和 `n_action_steps` 设置样本长度、观测帧数和执行步数，支持 `agent.pc_dim` 的配方可指定点云通道数。`hand_query_foresight` 用 `agent.foresight_enabled` 切换辅助损失，两组采用相同窗口，未来监督间隔由 `n_action_steps` 决定。[Hand Query 消融实验](HandQuery消融实验.md)

| 位置 | 研究用途 |
| --- | --- |
| [configs](dexmani_policy/configs) | 选择观测字段、动作表示、时间窗口、模型与评测环境。 |
| [datasets](dexmani_policy/datasets) | 读取 Zarr 示教、按回合划分数据并采样观测和动作窗口。 |
| [agents](dexmani_policy/agents) | `policies/` 定义策略和训练目标，`obs_encoder/`、`action_decoders/` 和 `hand_prior/` 分别实现观测表征、动作生成和手姿先验。 |
| [training](dexmani_policy/training) | 拟合归一化参数、训练并保存 checkpoint，`pretrain/` 负责独立预训练。 |
| [evaluation](dexmani_policy/evaluation) 与 [env_runner](dexmani_policy/env_runner) | 组织评测分组和成功率统计，连接模拟器并记录回放。 |
| [deployment.py](dexmani_policy/deployment.py) | 用 `load_policy()` 恢复策略，通过 `predict()` 输出物理单位的动作序列。 |

## 策略配方

| 配方 | 核心区别 | 论文 | 官方代码仓库 |
| --- | --- | --- | --- |
| [dp](dexmani_policy/configs/dp.yaml) | 用 RGB 和机器人状态作为条件，通过扩散模型生成动作序列。 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) |
| [dp3](dexmani_policy/configs/dp3.yaml) | 用 XYZ 点云和机器人状态作为条件，通过扩散模型生成动作序列。 | [3D Diffusion Policy](https://arxiv.org/abs/2403.03954) | [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 本仓库的流匹配基线，融合 RGB 与点云特征。`agent.factorized=true` 时采用 DeCAL 的手臂与手部动作分解。 | [Flow Matching（基础方法）](https://arxiv.org/abs/2210.02747) · [DeCAL（动作分解）](https://arxiv.org/abs/2609.09119) | [flow_matching（方法库）](https://github.com/facebookresearch/flow_matching) · [DeCAL（动作分解）](https://github.com/AureleoPKU/DeCAL) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 结合流匹配与一致性训练生成动作。 | [ManiFlow](https://arxiv.org/abs/2509.01819) | [geyan21/ManiFlow_Policy](https://github.com/geyan21/ManiFlow_Policy) |
| [r3d](dexmani_policy/configs/r3d.yaml) | 用预训练的 Uni3D 编码场景点云。`agent.use_aux_ee=true` 启用末端姿态辅助预测。 | [R3D](https://arxiv.org/abs/2604.15281) | [Wushr-Lance/R3D-Policy](https://github.com/Wushr-Lance/R3D-Policy) |
| [sat](dexmani_policy/configs/sat.yaml) | 融合 RGB、点云和关节状态，用 Rectified Flow 预测 xArm7 与 XHand 的关节动作。 | [Structural Action Transformer](https://arxiv.org/abs/2603.03960) | [XiaohanLei/SAT](https://github.com/XiaohanLei/SAT) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 预测 7 维手臂动作和一个连续的手姿排序值，推理时将排序值量化为码本中的手姿。 | [Learning Dexterous Manipulation with Quantized Hand State](https://arxiv.org/abs/2509.17450) | [rise-policy/DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| [dexlatent](dexmani_policy/configs/dexlatent.yaml) | 采用 XL-VLA 的 DexLatent 手姿表示，在连续潜空间预测手部动作，同时预测手臂动作。 | [XL-VLA](https://arxiv.org/abs/2603.10158) | [EmptyBlueBox/DexLatent（手姿模型）](https://github.com/EmptyBlueBox/DexLatent) |
| [afro](dexmani_policy/configs/afro.yaml) | 从示教中学习场景动力学表征，预训练观测编码器。 | [Bootstrap Dynamic-Aware 3D Visual Representation](https://arxiv.org/abs/2512.00074) | [KolaKivy/AFRO](https://github.com/KolaKivy/AFRO) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | 通过手与物体的接触和协调关系预训练观测编码器。 | [CordViP](https://arxiv.org/abs/2502.08449) | [xuanxuanzzzii/cordvip](https://github.com/xuanxuanzzzii/cordvip) |
| [adaptac](dexmani_policy/configs/adaptac.yaml) | 根据指尖合力或逐触点力的历史预测未来触觉，再用预测结果引导动作生成。 | [Adaptive Visuo-Tactile Fusion with Predictive Force Attention](https://arxiv.org/abs/2505.13982) | [kingchou007/adaptac-dex](https://github.com/kingchou007/adaptac-dex) |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | 本仓库方法，用腕部位姿、指尖位置和触觉力查询场景点云。 | — | [本仓库实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
| [hand_query_foresight](dexmani_policy/configs/hand_query_foresight.yaml) | 本仓库的 Hand Query 扩展，训练时用专家动作预测未来特征，与 EMA 编码器的目标对齐。 | — | [本仓库实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
