# DexMani Policy

DexMani Policy 是面向机械臂与灵巧手协同操作的模仿学习项目，研究**观测编码、动作表示和轨迹生成**对操作表现的影响。策略根据 RGB 图像或点云等观测预测一段动作，执行前几步后用新观测重新规划。

[环境安装](UPGRADE.md) · [视觉权重与特征缓存](data/README.md) · [SSH 远程训练](SSH服务器训练部署.md) · [代码规范](code_style.md)

## 训练与续训

以 DP3 的 `pour` 任务为例。准备好 DexManiSim 示教 `robot_data/dexmani_sim/pour.zarr` 后，在仓库根目录运行以下命令。

```bash
python -m dexmani_policy.train --config-name dp3 task_name=pour
```

首次试跑可追加 `+max_updates=100`，按完整学习率计划训练 100 步。要从最新断点续训，将下方的 `RUN_DIR` 替换为 `experiments/dp3/pour/` 下本次训练的目录。

```bash
python -m dexmani_policy.resume --run RUN_DIR
```

## 闭环评测

评测使用训练断点指定的模拟器。以下命令在 DexManiSim 中运行一个回合，保存回放所需的初始状态和动作序列。

```bash
python -m dexmani_policy.evaluate RUN_DIR --eval-seeds 0 --episodes-per-seed 1 --save-replay
```

DexManiSim 和 DexJoCo 支持回放并导出 RGB、深度、点云和相机标定数据。将 `EVAL_DIR` 替换为本次评测生成的 `result_details.json` 所在目录。

```bash
python -m dexmani_policy.replay_eval --eval-dir EVAL_DIR --eval-seed 0 --episode-index 0
```

- **DexJoCo** 的评测和回放命令前加 `bash ../dexjoco/scripts/run_policy.sh`。
- **DexMani Twin** 的项目路径默认为 `../dexmani_twin`，可通过 `DEXMANI_TWIN_ROOT` 指定。

## 策略一览

策略名链接到实现，配置名对应训练命令的 `--config-name`。

### RGB 观测

| 策略 | 配置名 | 核心方法 | 参考 |
| --- | --- | --- | --- |
| [Diffusion Policy](dexmani_policy/policies/dp.py) | [`dp`](dexmani_policy/configs/dp.yaml) | 融合 RGB 和机器人状态，用时序 U-Net 对动作序列去噪 | [论文](https://arxiv.org/abs/2303.04137) · [代码](https://github.com/real-stanford/diffusion_policy) |
| [HivePolicy](dexmani_policy/policies/hive_policy.py) | [`hive_policy`](dexmani_policy/configs/hive_policy.yaml) | 以单帧 DINO 特征为条件做流匹配，可加入机器人状态 | [论文](https://arxiv.org/abs/2611.30813) · [代码](https://github.com/KolaKivy/HIVE-Bench) |
| [VO-DP](dexmani_policy/policies/vodp.py) | [`vodp`](dexmani_policy/configs/vodp.yaml) | 用单帧 VGGT 几何特征查询语义特征。见[特征提取](data/README.md#vo-dp) | [论文](https://arxiv.org/abs/2510.15530v4) · [代码](https://github.com/D-Robotics-AI-Lab/DRRM/tree/vodp) |
| [R3DP-SV](dexmani_policy/policies/r3dp.py) | [`r3dp`](dexmani_policy/configs/r3dp.yaml) | 单任务、单视角。VGGT 定期刷新几何特征，TFPNet 在帧间递推。见[两阶段训练](data/README.md#r3dp) | [论文](https://arxiv.org/abs/2603.14498v2) · [代码](https://github.com/dazazh/R3DP) |
| [GAP](dexmani_policy/policies/gap.py) | [`gap`](dexmani_policy/configs/gap.yaml) | 训练时联合预测动作序列和窗口末帧的几何特征。见[特征提取](data/README.md#gap) | [论文](https://arxiv.org/abs/2602.23814) · [代码](https://github.com/Chongyang-99/GAP) |

### 点云观测

| 策略 | 配置名 | 核心方法 | 参考 |
| --- | --- | --- | --- |
| [DP3](dexmani_policy/policies/dp3.py) | [`dp3`](dexmani_policy/configs/dp3.yaml) | 用全局点云特征和机器人状态引导动作去噪 | [论文](https://arxiv.org/abs/2403.03954) · [代码](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [CordViP](dexmani_policy/policies/cordvip.py) | [`cordvip`](dexmani_policy/configs/cordvip.yaml) | 分别编码手部和物体点云，支持用关节预测和接触监督[预训练编码器](dexmani_policy/configs/pretrain/cordvip.yaml) | [论文](https://arxiv.org/abs/2502.08449) · [代码](https://github.com/xuanxuanzzzii/cordvip) |
| [ManiFlow](dexmani_policy/policies/maniflow.py) | [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 以逐点特征和机器人状态为条件，联合优化流匹配与一致性目标 | [论文](https://arxiv.org/abs/2509.01819) · [代码](https://github.com/geyan21/ManiFlow_Policy) |
| [SemGeoFlow](dexmani_policy/policies/semgeoflow.py) | [`semgeoflow`](dexmani_policy/configs/semgeoflow.yaml) | 按 XYZ 或 XYZRGB 输入自动选择局部 MLP 宽度（32 或 64），在池化前融合相对坐标与可选颜色，经空间注意力和同帧状态融合后送入 ManiFlow 动作模型 | 本项目对照策略 |
| [FlowMatch](dexmani_policy/policies/flowmatch.py) | [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 在连续动作空间做流匹配，作为手姿量化和动作压缩的对照 | [流匹配论文](https://arxiv.org/abs/2210.02747) · [算法库](https://github.com/facebookresearch/flow_matching) |
| [DQ-RISE](dexmani_policy/policies/dqrise.py) | [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 用[有序码本](dexmani_policy/configs/pretrain/vqvae.yaml)中的位置表示手姿，联合生成手姿和机械臂轨迹 | [论文](https://arxiv.org/abs/2509.17450) · [代码](https://github.com/rise-policy/DQ-RISE) |
| [CoLA-Flow](dexmani_policy/policies/cola_flow.py) | [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | 用[预训练的时序 VAE](dexmani_policy/configs/pretrain/temporal_vae.yaml) 压缩动作片段，在潜空间做流匹配 | [论文](https://arxiv.org/abs/2601.23087) |
| [SAT](dexmani_policy/policies/sat.py) | [`sat`](dexmani_policy/configs/sat.yaml) | 将每个动作维度的整段轨迹表示为一个 token，建模维度间的关系 | [论文](https://arxiv.org/abs/2603.03960) · [代码](https://github.com/XiaohanLei/SAT) |
| [HanToken](dexmani_policy/policies/hantoken.py) | [`hantoken`](dexmani_policy/configs/hantoken.yaml) | 根据点云和本体状态直接预测单臂腕部与手指轨迹 | [论文](https://arxiv.org/abs/2612.12561) · [数据与权重](https://github.com/YananZHOU5555/HanToken) |
