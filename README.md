# DexMani Policy

从仿真或真机示教训练灵巧手操作策略，在闭环仿真中比较观测、动作表示和学习目标。

## 快速使用

### 安装

在仓库根目录创建脚本使用的 `policy` 环境。

```bash
conda create -n policy python=3.10
conda activate policy
```

先安装与本机 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1。点云策略还需要匹配的 PyTorch3D。

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

### dexmani_sim

以 DP3 训练 `multi_grasp` 为例。安装 `dexmani_sim`，将示教放在 `robot_data/dexmani_sim/multi_grasp.zarr`，并准备该任务的评测种子池。 [仿真数据准备](https://github.com/haoyangzhanglab/dexmani_sim)

```bash
RUN=experiments/train/dp3/multi_grasp/run01
bash scripts/training/train.sh dp3 task_name=multi_grasp hydra.run.dir="$RUN"
bash scripts/eval/evaluate.sh --checkpoint "$RUN/checkpoints/latest.pt" --episodes 100
```

新实验使用新的 `RUN` 目录。要沿用原数据和训练进度，在 `policy` 环境运行 `python -m dexmani_policy.training.resume --run "$RUN"`。
续训可用 `--total-steps` 调整总步数。每次启动训练时，`RUN/config.yaml` 记录本次实际采用的配置，每个 checkpoint 的 `effective_config` 记录保存该步时的配置。

### DexJoCo

将导出的示教放在 `robot_data/dexjoco/<task>.zarr`。`dp3_dexjoco` 使用点云和本体状态，`flowmatch_dexjoco` 还使用 RGB 和相机标定。两者均预测绝对动作 `action_rotvec`。数据导出、专家回放和评测协议见 [DexJoCo 使用指南](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md)。

```bash
RECIPE=flowmatch_dexjoco  # 也可使用 dp3_dexjoco
RUN=experiments/train/${RECIPE}/water_plant/run01
bash scripts/training/train.sh "$RECIPE" task_name=water_plant hydra.run.dir="$RUN"
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate --checkpoint "$RUN/checkpoints/latest.pt"
```

## 策略配置

| 配方 | 本仓库采用的方法 | 官方论文 | 官方代码仓库 |
|---|---|---|---|
| `dp` | RGB 扩散策略 | [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) |
| `dp3` | XYZ 点云与关节状态扩散策略 | [3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations](https://arxiv.org/abs/2403.03954) | [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| `r3d` | 预训练三维表征 | [R3D: Revisiting 3D Policy Learning](https://arxiv.org/abs/2604.15281) | [Wushr-Lance/R3D-Policy](https://github.com/Wushr-Lance/R3D-Policy) |
| `maniflow` | 流匹配与一致性训练 | [ManiFlow: A General Robot Manipulation Policy via Consistency Flow Training](https://arxiv.org/abs/2509.01819) | [allenai/maniflow](https://github.com/allenai/maniflow) |
| `sat` | 按关节生成轨迹 | [Structural Action Transformer for 3D Dexterous Manipulation](https://arxiv.org/abs/2603.03960) | [XiaohanLei/SAT](https://github.com/XiaohanLei/SAT) |
| `dqrise` | 7 维手臂动作与单个手型编号联合预测。[XHand 码本预训练与初始化](data/README.md#项目内预训练产物) | [Learning Dexterous Manipulation with Quantized Hand State](https://arxiv.org/abs/2509.17450) | [rise-policy/DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| `dexlatent` | 采用 XHand 连续手姿先验 | [Cross-Hand Latent Representation for Vision-Language-Action Models](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Cross-Hand_Latent_Representation_for_Vision-Language-Action_Models_CVPR_2026_paper.html) | [EmptyBlueBox/DexLatent](https://github.com/EmptyBlueBox/DexLatent) |
| `afro` | 场景动力学预训练 | [Bootstrap Dynamic-Aware 3D Visual Representation for Scalable Robot Learning](https://arxiv.org/abs/2512.00074) | [KolaKivy/AFRO](https://github.com/KolaKivy/AFRO) |
| `cordvip` | 手物接触与协调表征 | [CordViP: Correspondence-based Visuomotor Policy for Dexterous Manipulation in Real-World](https://arxiv.org/abs/2502.08449) | [xuanxuanzzzii/cordvip](https://github.com/xuanxuanzzzii/cordvip) |
| `adaptac` | 未来接触力引导动作 | [Adaptive Visuo-Tactile Fusion with Predictive Force Attention for Dexterous Manipulation](https://arxiv.org/abs/2505.13982) | [kingchou007/adaptac-dex](https://github.com/kingchou007/adaptac-dex) |
| `hand_query` | 腕部与五指关键点 Query、逐指局部力门控、多层点云特征和 3D 几何交叉注意力 | 本仓库方法 | — |

**本仓库配方**

- `flowmatch` 是 19 维关节空间的流匹配基线。可选的手臂与手部分解模式借鉴了 DeCAL 的动作表示。[本地配方](dexmani_policy/configs/flowmatch.yaml) · [DeCAL: Towards Physically-Grounded Dexterous Vision-Language-Action Models via Contact-Aware Latent Co-Imagination](https://arxiv.org/abs/2609.09119) · [AureleoPKU/DeCAL](https://github.com/AureleoPKU/DeCAL)
- `hand_query` 使用 4 层 Point Transformer 提取场景点特征，以 Wrist + 五指 XYZ 构造 6 个空间 Query；局部 3D Force 仅通过逐指残差门控调制对应指尖 Query，再由相对 3D 几何偏置 Cross-Attention 检索点云初始特征及各层中间特征。[本地配方](dexmani_policy/configs/hand_query.yaml)

## 文档

- [预训练权重](data/README.md)
- [SSH 远程训练](SSH服务器训练部署.md)


训练示例：

```bash
RUN=experiments/train/hand_query/multi_grasp/run01
bash scripts/training/train.sh hand_query task_name=multi_grasp hydra.run.dir="$RUN"
```


`hand_query` 数据约定：`point_cloud`、`eef_pose` 和 `fingertip_xyz` 必须处于同一机器人 Base Frame；`eef_pose` 为 `[xyz, rot6d]`，`fingertip_xyz` 和 `finger_tactile_force` 的五指顺序均为拇指、食指、中指、无名指、小指。配套 `dexmani_sim` 的 `finger_tactile_force` 已按传感器量程归一化；若使用原始牛顿值，应通过 `agent.tactile_force_scale` 设置每轴缩放量。
