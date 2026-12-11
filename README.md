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

默认用 `eval_seeds=[0, 1, 2]` 评测同一训练 checkpoint，每个种子运行 50 个回合。`eval/<eval_run>/result_details.json` 的 `seed_results` 记录逐回合结果和各评测种子的成功率。`Success Rate Mean ± Std` 是这些成功率的均值与样本标准差，对应顶层 `statistics` 中的 `success_rate_mean` 和 `success_rate_std`。样本标准差反映评测场景采样和执行随机性带来的波动，只有一个评测种子时为 `null`。衡量不同 `training.seed` 间的性能波动需比较各自训练得到的 checkpoint。

DexManiSim 用每个 `eval_seed` 独立打乱已排序的官方场景种子池，取前 `episodes_per_seed` 个场景。同一种子内无放回，减少回合数会保留原序列的前缀，请求回合数超过池容量会报错。不同评测种子可能抽到同一场景，因此不能将所有评测回合视为相互独立的场景样本。每回合记录实际使用的 `episode_seed`，供逐场景比较和回放。

DexJoCo 用每个 `eval_seed` 初始化一个环境，连续调用 `reset()` 生成该种子的各个回合。

```bash
# 自定义评测种子
python -m dexmani_policy.evaluate "$RUN" \
    --eval-seeds 42 43 44 \
    --episodes-per-seed 50

# 快速评测
python -m dexmani_policy.evaluate "$RUN" \
    --eval-seeds 42 \
    --episodes-per-seed 10

# DexManiSim 完整官方场景池（当前每个池有 200 个场景）
python -m dexmani_policy.evaluate "$RUN" \
    --eval-seeds 42 \
    --episodes-per-seed 200
```

评测默认加载 `checkpoints/latest.pt`，按训练配置选择 EMA 或原始权重。可用 `--weights raw` 或 `--weights ema` 切换权重，用 `--inference-steps` 调整推理步数。

如需回放，评测时加 `--save-replay`。用 `eval_seed` 和从 0 开始的 `episode_index` 定位回合。下面的示例只录制并回放一个回合，`--output-dir` 指向新目录或空目录。

```bash
EVAL_DIR="$RUN/eval/replay_example"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 --save-replay --output-dir "$EVAL_DIR"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

## 策略配方

下表中的配置文件通过 `agent._target_` 指向策略实现。网络和采样参数按 `agent.encoder`、`agent.backbone`、`agent.decoder` 分组，动作维度和所需状态维度在训练初始化时从数据确定。`horizon` 控制样本窗口长度，`n_obs_steps` 控制观测帧数，`n_action_steps` 控制每次预测后执行的步数。部署时用 `load_policy()` 加载 checkpoint，调用 `predict()` 获取物理单位的动作序列。[部署入口](dexmani_policy/deployment.py)

| 配方 | 方法 | 论文 | 参考实现 |
| --- | --- | --- | --- |
| [dp](dexmani_policy/configs/dp.yaml) | 用 RGB 和机器人状态引导扩散模型生成动作序列。 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) |
| [dp3](dexmani_policy/configs/dp3.yaml) | 用 XYZ 点云和机器人状态引导扩散模型生成动作序列。 | [3D Diffusion Policy](https://arxiv.org/abs/2403.03954) | [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 融合 RGB 与点云的流匹配基线。`agent.backbone.factorized=true` 时按 DeCAL 将 19 维关节动作分为 7 维手臂和 12 维手部动作。 | [Flow Matching（基础方法）](https://arxiv.org/abs/2210.02747) · [DeCAL（动作分解）](https://arxiv.org/abs/2609.09119) | [flow_matching（方法库）](https://github.com/facebookresearch/flow_matching) · [DeCAL（动作分解）](https://github.com/AureleoPKU/DeCAL) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 结合流匹配与一致性训练生成动作。 | [ManiFlow](https://arxiv.org/abs/2509.01819) | [geyan21/ManiFlow_Policy](https://github.com/geyan21/ManiFlow_Policy) |
| [sat](dexmani_policy/configs/sat.yaml) | 融合 RGB、点云和关节状态，用 Rectified Flow 预测 xArm7 与 XHand 的关节动作。 | [Structural Action Transformer](https://arxiv.org/abs/2603.03960) | [XiaohanLei/SAT](https://github.com/XiaohanLei/SAT) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 预测 7 维手臂动作和一个连续的手姿排序值，推理时将排序值量化为码本中的手姿。 | [Learning Dexterous Manipulation with Quantized Hand State](https://arxiv.org/abs/2509.17450) | [rise-policy/DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | 通过手与物体的接触和协调关系预训练观测编码器。 | [CordViP](https://arxiv.org/abs/2502.08449) | [xuanxuanzzzii/cordvip](https://github.com/xuanxuanzzzii/cordvip) |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | 用腕部和五个指尖查询场景点云，各指尖查询由对应的触觉力调制。DiT-X 以提取的特征为条件，通过 Rectified Flow 预测 19 维关节动作序列。 | — | [本仓库实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
| [glhq](dexmani_policy/configs/glhq.yaml) | 每帧用 6 个手部、8 个 RGB 和 1 个关节状态 token 表示观测。两帧合成 30 个条件 token，DiT-X Rectified Flow 生成 16 步、19 维关节轨迹。 | — | [本仓库实现](dexmani_policy/agents/policies/glhq_flowmatch.py) |

GLHQ 从 `data/pretrained/dinov2-small` 加载冻结的 DINOv2 ViT-S/14，以 batch 128、BF16 训练。默认 16 步轨迹含 1 个历史动作位置，`predict_action` 返回 15 个未来动作，闭环每次执行前 8 步。以下 Bash 命令各自启动一次实验。

```bash
glhq() { python -m dexmani_policy.train --config-name=glhq "$@"; }

glhq
glhq agent.encoder.rgb_resampler_config.num_queries=4   # 双帧 22 个 token
glhq agent.encoder.rgb_resampler_config.num_queries=16  # 双帧 46 个 token
glhq agent.encoder.geometry_attention_config.distance_bias=none  # 仅关闭指尖固定距离先验
glhq agent.encoder.geometry_attention_config.geometry_frame=base
glhq agent.encoder.qk_norm=false  # 关闭 RGB Resampler、几何注意力和手部协调层的 QK-Norm
glhq agent.encoder.hand_coordination_config.depth=0
```

关闭模态时同步删除对应的 encoder 和 normalization 配置，并指定数据集读取的字段。Hydra 1.3 删除值为 `null` 的键时会报错，因此关闭 state 时先给 `state_dim` 临时赋值，再删除该键以跳过维度推断。

```bash
# No-RGB GLHQ 保留关节状态、腕部相对几何注意力和手部协调层。
glhq '~initialization.rgb' '~agent.encoder.rgb_backbone_name' \
  '~agent.encoder.rgb_backbone_config' '~agent.encoder.rgb_resampler_config' '~normalization.rgb' \
  'dataset.sensor_modalities=[point_cloud,eef_pose,fingertip_xyz,finger_tactile_force,joint_state]'

# 关闭关节状态分支
glhq '~agent.encoder.state_key' agent.encoder.state_dim=19 '~agent.encoder.state_dim' \
  '~agent.encoder.state_hidden_dims' '~normalization.joint_state' \
  'dataset.sensor_modalities=[point_cloud,eef_pose,fingertip_xyz,finger_tactile_force,rgb]'

# 关闭逐指触觉调制
glhq '~agent.encoder.tactile_hidden_dim' '~agent.encoder.tactile_force_scale' \
  '~agent.encoder.tactile_residual_scale' '~normalization.finger_tactile_force' \
  'dataset.sensor_modalities=[point_cloud,eef_pose,fingertip_xyz,rgb,joint_state]'
```

原始 Hand Query 基线使用独立配方 `python -m dexmani_policy.train --config-name=hand_query`。
