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

以 `multi_grasp` 为例。安装 `dexmani_sim`，将示教放在 `robot_data/dexmani_sim/multi_grasp.zarr`，并准备该任务的评测种子池。 [仿真数据准备](https://github.com/haoyangzhanglab/dexmani_sim)

```bash
RECIPE=dp3  # 四路手部与场景观测可选 hand_query，启用未来触觉监督可选 hand_query_foresight
RUN=experiments/train/${RECIPE}/multi_grasp/run01
bash scripts/training/train.sh "$RECIPE" task_name=multi_grasp hydra.run.dir="$RUN"
bash scripts/eval/evaluate.sh --checkpoint "$RUN/checkpoints/latest.pt" --episodes 100
```

新实验使用新的 `RUN` 目录。要沿用原数据和训练进度，在 `policy` 环境运行 `python -m dexmani_policy.training.resume --run "$RUN"`。

### DexJoCo

将导出的示教放在 `robot_data/dexjoco/<task>.zarr`，用 `+eval=dexjoco_env` 加载 DexJoCo 的数据和环境配置。三种配方都使用 `proprio` 并预测绝对动作 `action_rotvec`。`dp` 使用 RGB，`dp3` 使用点云，`flowmatch` 使用 RGB、点云和相机标定。 [数据导出、专家回放与评测](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md)

```bash
RECIPE=flowmatch  # 也可使用 dp 或 dp3
RUN=experiments/train/${RECIPE}/water_plant/run01
bash scripts/training/train.sh "$RECIPE" +eval=dexjoco_env task_name=water_plant hydra.run.dir="$RUN"
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate --checkpoint "$RUN/checkpoints/latest.pt"
```

## 策略配置

| 配方 | 本仓库采用的方法 | 官方论文 | 官方代码仓库 |
|---|---|---|---|
| `dp` | RGB 扩散策略 | [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) |
| `dp3` | XYZ 点云与关节状态扩散策略 | [3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations](https://arxiv.org/abs/2403.03954) | [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| `r3d` | 预训练三维表征 | [R3D: Revisiting 3D Policy Learning](https://arxiv.org/abs/2604.15281) | [Wushr-Lance/R3D-Policy](https://github.com/Wushr-Lance/R3D-Policy) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 流匹配与一致性训练 | [ManiFlow: A General Robot Manipulation Policy via Consistency Flow Training](https://arxiv.org/abs/2509.01819) | [allenai/maniflow](https://github.com/allenai/maniflow) |
| [sat](dexmani_policy/configs/sat.yaml) | 官方 SAT 动作 Backbone 与 DexMani RGB‑3D 观测编码器 | [Structural Action Transformer for 3D Dexterous Manipulation](https://arxiv.org/abs/2603.03960) | [XiaohanLei/SAT 固定提交](https://github.com/XiaohanLei/SAT/tree/cd7c0a8877d6090a9a85ebee0ceca961830b3654) |
| `dqrise` | 7 维手臂动作与单个手型编号联合预测。[XHand 码本预训练与初始化](data/README.md#项目内预训练产物) | [Learning Dexterous Manipulation with Quantized Hand State](https://arxiv.org/abs/2509.17450) | [rise-policy/DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| `dexlatent` | 采用 XHand 连续手姿先验 | [Cross-Hand Latent Representation for Vision-Language-Action Models](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Cross-Hand_Latent_Representation_for_Vision-Language-Action_Models_CVPR_2026_paper.html) | [EmptyBlueBox/DexLatent](https://github.com/EmptyBlueBox/DexLatent) |
| `afro` | 场景动力学预训练 | [Bootstrap Dynamic-Aware 3D Visual Representation for Scalable Robot Learning](https://arxiv.org/abs/2512.00074) | [KolaKivy/AFRO](https://github.com/KolaKivy/AFRO) |
| `cordvip` | 手物接触与协调表征 | [CordViP: Correspondence-based Visuomotor Policy for Dexterous Manipulation in Real-World](https://arxiv.org/abs/2502.08449) | [xuanxuanzzzii/cordvip](https://github.com/xuanxuanzzzii/cordvip) |
| `adaptac` | 未来接触力引导动作 | [Adaptive Visuo-Tactile Fusion with Predictive Force Attention for Dexterous Manipulation](https://arxiv.org/abs/2505.13982) | [kingchou007/adaptac-dex](https://github.com/kingchou007/adaptac-dex) |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | 用腕部与指尖位置、触觉力查询场景点云 | 本仓库方法 | — |
| [hand_query_foresight](dexmani_policy/configs/hand_query_foresight.yaml) | 训练时用手部 Query 和专家动作预测执行 `n_action_steps` 步后的五指触觉力 | 本仓库方法 | — |

**本仓库配方**

- `flowmatch` 是 19 维关节空间的流匹配基线。可选的手臂与手部分解模式借鉴了 DeCAL 的动作表示。[本地配方](dexmani_policy/configs/flowmatch.yaml) · [DeCAL: Towards Physically-Grounded Dexterous Vision-Language-Action Models via Contact-Aware Latent Co-Imagination](https://arxiv.org/abs/2609.09119) · [AureleoPKU/DeCAL](https://github.com/AureleoPKU/DeCAL)
- `sat` 用两帧 RGB、点云、相机标定和关节状态预测 xArm7 + XHand 的 19 维绝对关节动作。默认预测 16 步，返回 15 步未来动作，仿真每轮执行前 8 步。推理从零开始做 10 步 Euler 积分，RTC 关闭。训练前用 `bash scripts/utils/download_pretrained.sh dinov2` 准备 DINOv2 权重。
- `hand_query` 要求 `point_cloud`、`eef_pose` 和 `fingertip_xyz` 使用同一机器人基座坐标系，位置单位为米。`eef_pose` 的腕部 XYZ 后依次存放旋转矩阵第一列和第二列。`fingertip_xyz` 与 `finger_tactile_force` 均按拇指、食指、中指、无名指、小指排列。力使用各指传感器的局部坐标系，并按量程归一化。
- `hand_query_foresight` 复用上述观测与推理路径。默认两帧观测 `O[0:2]` 与专家动作 `A[1:9]` 对应标签 `F[9]`。采样时仅保留标签仍在同一 episode 内的窗口。调整执行步数时，覆盖顶层 `n_action_steps` 即可同步动作窗口和标签。

## 文档

- [预训练权重](data/README.md)
- [SSH 远程训练](SSH服务器训练部署.md)
