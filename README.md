# DexMani Policy

DexMani Policy 从仿真或真机示教中学习灵巧操作策略，支持在 DexManiSim 和 DexJoCo 中做闭环评测。

## 安装与数据准备

在 Python 3.10 环境中先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再从本仓库根目录安装项目。使用点云采样或近邻查询的配方还需安装与 PyTorch、CUDA 匹配的 PyTorch3D。[依赖版本](requirements.txt)

```bash
python -m pip install -r requirements.txt -e .
```

默认任务是 `pick_apple_messy`，示教路径是 `robot_data/dexmani_sim/pick_apple_messy.zarr`。用 `task_name` 选择其他任务，用 `zarr_path` 指定自定义数据路径。[示教与预训练权重](data/README.md) · [SSH 服务器训练部署](SSH服务器训练部署.md)

## 训练

以下示例从头训练 Hand Query。每次新训练使用独立目录，生效配置、训练指标和最新 checkpoint 分别保存在 `config.yaml`、`metrics.jsonl` 和 `checkpoints/latest.pt`。

```bash
RUN=experiments/hand_query/pick_apple_messy/example
python -m dexmani_policy.train --config-name=hand_query hydra.run.dir="$RUN"
```

**继续同一次实验**时，从最新 checkpoint 恢复训练步数、优化器、学习率计划和采样进度。可加 `--total-steps 150000` 按新的总更新步数重算学习率计划。原示教搬迁后可加 `--zarr-path` 指定新路径，恢复时会核对按原顺序选中的训练回合来源、起止行和窗口总数。数据内容须由研究者保证一致。

```bash
python -m dexmani_policy.training.resume --run "$RUN"
```

**用已有策略开始新实验**时，通过 `initialization.policy` 继承 checkpoint 的完整模型配置、原始权重、Normalizer、动作与观测约定，以及采样与执行窗口。新配方决定示教路径、划分、增强和训练超参数。EMA 从载入的模型初始化，优化器、学习率计划和训练步数从零开始。新数据须提供相同的观测字段与维度、动作语义、预处理和控制周期。

```bash
python -m dexmani_policy.train --config-name=hand_query \
  hydra.run.dir="${RUN}_warm" initialization.policy="$RUN/checkpoints/latest.pt" training.seed=43
```

ManiFlow 在 PyTorch 2.4.1、RTX 4090 D 上使用 `reduce-overhead` 并累积两个 microbatch 时曾出现非有限梯度，同一设置改用 `training.compile_mode=default` 可正常更新。

## 闭环评测与回放

在评测机器上安装所用模拟器。若模拟器仓库与本项目同级，DexManiSim 的安装命令为 `python -m pip install -e ../DexMani_Sim`，DexJoCo 为 `python -m pip install -e '../dexjoco/dexjoco[policy]'`。无显示器运行 DexJoCo 时先执行 `export MUJOCO_GL=egl`。

```bash
python -m dexmani_policy.evaluate "$RUN"
```

评测默认加载 `checkpoints/latest.pt`，按训练配置选择 EMA 或原始权重。默认评测 3 组、每组 50 个回合，在 `eval/<eval_run>/result_details.json` 中记录各组成功率、均值和样本标准差。可用 `--weights raw` 或 `--weights ema` 切换权重，用 `--inference-steps` 调整推理步数。

如需回放，评测时加 `--save-replay` 并指定新目录或空目录。下面的示例回放种子组 0 的第一个回合。

```bash
EVAL_DIR="$RUN/eval/replay_example"
python -m dexmani_policy.evaluate "$RUN" --save-replay --output-dir "$EVAL_DIR"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

## 策略配方

下表中的配置文件通过 `agent._target_` 指向策略实现。网络和采样参数按 `agent.encoder`、`agent.backbone`、`agent.decoder` 分组，动作维度和所需状态维度在训练初始化时从数据确定。`horizon` 控制样本窗口长度，`n_obs_steps` 控制观测帧数，`n_action_steps` 控制每次预测后执行的步数。部署时用 `load_policy()` 加载 checkpoint，调用 `predict()` 获取物理单位的动作序列。[部署入口](dexmani_policy/deployment.py)

比较 Hand Query 的前瞻辅助损失时，两组都用 `hand_query_foresight` 配方，对照组设 `agent.foresight.enabled=false`，以保持采样窗口一致。设 `K=n_action_steps`，观测历史截至 `t`，预测器以 `a[t:t+K]` 为条件，监督目标取自 `o[t+K]`。仅启用力损失时，未来标签只读取指尖力。[Hand Query 消融实验](HandQuery消融实验.md)

| 配方 | 方法 | 论文 | 参考实现 |
| --- | --- | --- | --- |
| [dp](dexmani_policy/configs/dp.yaml) | 用 RGB 和机器人状态引导扩散模型生成动作序列。 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) |
| [dp3](dexmani_policy/configs/dp3.yaml) | 用 XYZ 点云和机器人状态引导扩散模型生成动作序列。 | [3D Diffusion Policy](https://arxiv.org/abs/2403.03954) | [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 融合 RGB 与点云的流匹配基线。`agent.backbone.factorized=true` 时按 DeCAL 将 19 维关节动作分为 7 维手臂和 12 维手部动作。 | [Flow Matching（基础方法）](https://arxiv.org/abs/2210.02747) · [DeCAL（动作分解）](https://arxiv.org/abs/2609.09119) | [flow_matching（方法库）](https://github.com/facebookresearch/flow_matching) · [DeCAL（动作分解）](https://github.com/AureleoPKU/DeCAL) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 结合流匹配与一致性训练生成动作。 | [ManiFlow](https://arxiv.org/abs/2509.01819) | [geyan21/ManiFlow_Policy](https://github.com/geyan21/ManiFlow_Policy) |
| [sat](dexmani_policy/configs/sat.yaml) | 融合 RGB、点云和关节状态，用 Rectified Flow 预测 xArm7 与 XHand 的关节动作。 | [Structural Action Transformer](https://arxiv.org/abs/2603.03960) | [XiaohanLei/SAT](https://github.com/XiaohanLei/SAT) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 预测 7 维手臂动作和一个连续的手姿排序值，推理时将排序值量化为码本中的手姿。 | [Learning Dexterous Manipulation with Quantized Hand State](https://arxiv.org/abs/2509.17450) | [rise-policy/DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | 通过手与物体的接触和协调关系预训练观测编码器。 | [CordViP](https://arxiv.org/abs/2502.08449) | [xuanxuanzzzii/cordvip](https://github.com/xuanxuanzzzii/cordvip) |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | 本仓库方法，用腕部位姿、指尖位置和触觉力查询场景点云。 | — | [本仓库实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
| [hand_query_foresight](dexmani_policy/configs/hand_query_foresight.yaml) | 用专家动作预测未来手部 query。可用 EMA 编码器的 query 或示教指尖力作为监督，也可联合使用。 | — | [本仓库实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
