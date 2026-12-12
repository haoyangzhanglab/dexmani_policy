# DexMani Policy

DexMani Policy 从仿真或真机示教中学习灵巧操作策略，支持在 DexManiSim 和 DexJoCo 中做闭环评测。

## 安装与数据准备

在 Python 3.10 环境中安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，然后在仓库根目录执行以下命令。使用点云采样或近邻查询的配方还需安装匹配的 PyTorch3D。

```bash
python -m pip install -r requirements.txt -e .
```

默认读取 `robot_data/dexmani_sim/pick_apple_messy.zarr`。用 `task_name` 切换任务，用 `zarr_path` 指定其他示教路径。各策略所需的观测字段、视觉权重和预训练步骤见[数据准备指南](data/README.md)。远程运行见[服务器训练部署](SSH服务器训练部署.md)。

## 训练

用 `--config-name` 选择策略配方。以下示例训练 Hand Query，并将最新权重保存到 `$RUN/checkpoints/latest.pt`。

```bash
RUN=experiments/hand_query/pick_apple_messy/example
python -m dexmani_policy.train --config-name=hand_query hydra.run.dir="$RUN"
```

与双帧 Hand Query 的 `pour` 实验对照时，SAR-HQ 使用同样的 100 条示教和 50,000 步训练预算。训练与划分种子均沿用默认值 42。

```bash
python -m dexmani_policy.train --config-name=sar_hq task_name=pour \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000
```

做坐标读出消融时追加 `agent.backbone.metric_value=false`，场景的位置编码和帧嵌入仍参与检索。使用带 RGB 的点云时追加 `agent.encoder.pc_dim=6`。

DexJoCo 单臂 Panda + Allegro 支持 SAT、DQ-RISE 和 HanToken。用 `+eval=dexjoco_env` 同时切换示教和评测环境。DQ-RISE 先为当前任务训练 [Allegro 手姿码本](data/README.md#dq-rise-手姿码本)。

```bash
python -m dexmani_policy.train --config-name=sat +eval=dexjoco_env task_name=water_plant
python -m dexmani_policy.train --config-name=hantoken +eval=dexjoco_env task_name=water_plant
```

[单臂训练脚本](scripts/train_dexjoco.sh) 按任务分别训练策略。省略任务名时依次运行 `water_plant`、`hammer_nail`、`pick_bucket`、`fold_glasses`、`pinch_tongs`、`click_mouse`。脚本对 `click_mouse` 使用下文的右视角数据，其余任务使用默认视角。选择 `dqrise` 时，每个任务先单独训练码本，再启动策略训练。

```bash
./scripts/train_dexjoco.sh sat
./scripts/train_dexjoco.sh dqrise water_plant pinch_tongs
```

DexJoCo 的 `dp`、`dp3`、`maniflow`、`flowmatch` 共用同一份示教和 `proprio`、`action_rotvec` 字段。对 `rand_obj/click_mouse` 使用右视角时，在 DexJoCo 导出阶段指定 `--rgb-key ego_right`，训练时选择对应的 Zarr。右相机位姿固定，导出 `rand_full` 时请使用默认的 `ego`。评测会沿用 checkpoint 中记录的相机，包括仅使用点云的策略。

```bash
python -m dexmani_policy.train --config-name=maniflow +eval=dexjoco_env task_name=click_mouse \
  zarr_path=robot_data/dexjoco/ego_right/click_mouse.zarr
```

DP 的 ResNet 默认使用全局平均池化。训练时将 `agent.encoder.rgb_backbone_config.spatial_softmax_keypoints` 设为 `32`，可使用 SpatialSoftmax 提取 32 个二维关键点，线性投影为每帧 64 维视觉特征。切换池化方式需要重新训练，评测时沿用 checkpoint 中的设置。

```bash
python -m dexmani_policy.train --config-name=dp +eval=dexjoco_env task_name=pinch_tongs \
  dataset.max_train_episodes=100 training.loop.total_train_steps=50000 training.seed=42 \
  horizon=48 n_obs_steps=2 n_action_steps=8 agent.decoder.prediction_type=epsilon \
  agent.decoder.num_inference_steps=20 dataset.rgb_preprocess_size=[224,224] \
  dataset.rgb_random_crop_size=[216,216] agent.encoder.rgb_backbone_config.image_size=[216,216] \
  agent.encoder.rgb_backbone_config.spatial_softmax_keypoints=32
```

训练中断后，从原实验目录恢复进度和优化器状态。

```bash
python -m dexmani_policy.training.resume --run "$RUN"
```

若要用已有策略开始新实验，指定新的输出目录和 `initialization.policy`。新实验继承模型和归一化参数，从第 0 步开始训练。新示教须沿用原策略的观测、动作语义、预处理和控制周期。

```bash
python -m dexmani_policy.train --config-name=hand_query \
  hydra.run.dir="${RUN}_warm" initialization.policy="$RUN/checkpoints/latest.pt"
```

## 闭环评测与回放

将 `RUN` 设为训练目录。默认对同一 checkpoint 使用评测种子 0、1、2，每个种子运行 50 个回合。汇报时统一写作「平均成功率 ± 样本标准差」，两项均按各评测种子的成功率计算。逐回合结果保存在 `$RUN/eval/<eval_run>/result_details.json`。以下示例假设模拟器仓库与本项目同级，回放示例中的 `EVAL_DIR` 需为新目录或空目录。

### DexManiSim

用 `python -m pip install -e ../DexMani_Sim` 安装模拟器后，在本项目根目录运行评测。

```bash
python -m dexmani_policy.evaluate "$RUN"
```

单回合记录与回放示例。

```bash
EVAL_DIR="$RUN/eval/replay_example"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 --save-replay --output-dir "$EVAL_DIR"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

### DexJoCo

在 Conda `policy` 环境中执行 `python -m pip install -e '../dexjoco/dexjoco[policy]'`。示教导出、评测和回放统一通过 DexJoCo 的 `run_policy.sh` 启动。脚本在 Python 启动前选择 Haswell OpenBLAS，将 BLAS 和 OpenMP 线程数设为 1，并设置 NumPy CPU 特性和 EGL。仅设置 `MUJOCO_GL=egl` 时，数值差异仍可能改变接触轨迹和成功判定。

闭环评测固定使用 `rand_obj`。每回合随机采样物体布局和桌高，相机、光照、桌面纹理和动力学的额外随机化均关闭。`protocol.train_group` 记录训练数据组，评测条件见 `protocol.env_kwargs`。

```bash
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

DexJoCo 评测可用 `--action-steps` 指定每次重规划前执行的控制步数，用 `--inference-steps` 指定每次预测的采样步数。只调整执行长度时，用评测选项即可。训练配置的 `n_action_steps` 还会影响示教末尾的填充。

可选的 `--blend-actions` 保持同步重规划，将上一段未执行的动作与新预测按时间对齐。重叠区首步使用旧计划，末步使用新计划，中间对位置和手指关节做线性插值，对末端旋转做 SO(3) 插值。两段至少需要重叠两步。对照实验去掉 `--blend-actions` 即可。

```bash
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" \
  --weights ema --action-steps 16 --inference-steps 20 --deterministic-cudnn --blend-actions
```

需要跨进程复核轨迹时，可在各组评测中统一加上 `--deterministic-cudnn`。它关闭 cuDNN 自动选核并启用确定性卷积，保留原有评测种子。该开关只控制 cuDNN，不保证不同设备或模拟器版本的轨迹完全一致。

单回合记录与回放示例。

```bash
EVAL_DIR="$RUN/eval/replay_example"
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" \
  --eval-seeds 0 --episodes-per-seed 1 --save-replay --output-dir "$EVAL_DIR"
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.replay_eval \
  --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

## 部署

部署时用 `load_policy()` 加载 checkpoint，调用 `predict()` 获取物理单位的动作序列。[部署入口](dexmani_policy/deployment.py)

## 策略配方

| 配方 | 方法 | 论文 | 参考实现 |
| --- | --- | --- | --- |
| [dp](dexmani_policy/configs/dp.yaml) | 用 RGB 和机器人状态引导扩散模型生成动作序列。 | [Diffusion Policy](https://arxiv.org/abs/2303.04137) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) |
| [dp3](dexmani_policy/configs/dp3.yaml) | 用 XYZ 点云和机器人状态引导扩散模型生成动作序列。 | [3D Diffusion Policy](https://arxiv.org/abs/2403.03954) | [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 融合 RGB 与点云的流匹配基线。`agent.backbone.factorized=true` 时分开编码和预测手臂与手指动作。xArm/XHand 使用 7 维手臂关节和 12 维手指关节，DexJoCo 单臂使用 6 维末端位姿和 16 维手指关节。 | [Flow Matching（基础方法）](https://arxiv.org/abs/2210.02747) · [DeCAL（动作分解）](https://arxiv.org/abs/2609.09119) | [flow_matching（方法库）](https://github.com/facebookresearch/flow_matching) · [DeCAL（动作分解）](https://github.com/AureleoPKU/DeCAL) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 结合流匹配与一致性训练生成动作。 | [ManiFlow](https://arxiv.org/abs/2509.01819) | [geyan21/ManiFlow_Policy](https://github.com/geyan21/ManiFlow_Policy) |
| [sat](dexmani_policy/configs/sat.yaml) | 每个动作维度的轨迹对应一个结构化 token，用 Rectified Flow 预测 xArm/XHand 的 19 维关节动作或 DexJoCo 单臂的 22 维末端与手指动作。 | [Structural Action Transformer](https://arxiv.org/abs/2603.03960) | [XiaohanLei/SAT](https://github.com/XiaohanLei/SAT) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 联合预测手臂动作和一个连续的手姿排序值。xArm/XHand 预测 7+1 维，DexJoCo 单臂预测 6+1 维，查表还原手指目标。 | [Learning Dexterous Manipulation with Quantized Hand State](https://arxiv.org/abs/2509.17450) | [rise-policy/DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | 通过手与物体的接触和协调关系预训练观测编码器。 | [CordViP](https://arxiv.org/abs/2502.08449) | [xuanxuanzzzii/cordvip](https://github.com/xuanxuanzzzii/cordvip) |
| [hantoken](dexmani_policy/configs/hantoken.yaml) | DexJoCo 单臂 Allegro 适配。由实测状态初始化 8 个腕部和 128 个手关节查询，联合注意力回归 32 步绝对位姿与关节目标。所有手关节和时间块共享四步读出。 | [HanToken](https://arxiv.org/html/2612.12561v1) | [官方项目](https://aus.bot/research/hantoken/) |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | 用腕部和五个指尖查询场景点云，各指尖查询由对应的触觉力调制。DiT-X 以提取的特征为条件，通过 Rectified Flow 预测 19 维关节动作序列。 | — | [本仓库实现](dexmani_policy/agents/policies/hand_query_flowmatch.py) |
| [sar_hq](dexmani_policy/configs/sar_hq.yaml) | 在 Hand Query 基础上，动作 token 在第 2、4、6 个 DiT-X Block 后，通过独立的交叉注意力检索两帧场景 patch。每个头聚合场景特征和相对最新腕部的 XYZ，检索结果经门控加回动作 token。 | — | [本仓库实现](dexmani_policy/agents/action_decoders/backbones/sar_ditx.py) |

HandQuery 和 SAR-HQ 都使用腕部旋转初始化手部查询。几何偏置 MLP 的输入是基座坐标系下的相对位移（场景点减手部关键点）、该位移的 Fourier 特征和归一化距离。两种策略默认使用 FP32 训练。
