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

先安装对应模拟器。若仓库与本项目同级，DexManiSim 用 `python -m pip install -e ../DexMani_Sim`，DexJoCo 用 `python -m pip install -e '../dexjoco/dexjoco[policy]'`。无显示器运行 DexJoCo 时先设置 `export MUJOCO_GL=egl`。

```bash
python -m dexmani_policy.evaluate "$RUN"
```

默认对同一 checkpoint 使用评测种子 0、1、2，每个种子运行 50 个回合。报告的成功率为三个种子成功率的均值与样本标准差。逐回合结果保存在 `eval/<eval_run>/result_details.json`。

要记录并回放一个回合，将 `EVAL_DIR` 指向新目录或空目录。

```bash
EVAL_DIR="$RUN/eval/replay_example"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 --save-replay --output-dir "$EVAL_DIR"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL_DIR" --eval-seed 0 --episode-index 0
```

部署时用 `load_policy()` 加载 checkpoint，调用 `predict()` 获取物理单位的动作序列。[部署入口](dexmani_policy/deployment.py)

## 策略配方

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

### GLHQ 距离先验消融

固定距离先验只作用于指尖查询。默认 8 个 head 中，2 个使用 0.05 m 尺度，2 个使用 0.12 m 尺度，其余 4 个为全局 head。将 `local_scales` 设为空列表可关闭固定距离先验，同时保留腕部相对几何编码和可学习的几何偏置。

```bash
python -m dexmani_policy.train \
  --config-name=glhq \
  'agent.encoder.geometry_attention_config.local_scales=[]'
```
