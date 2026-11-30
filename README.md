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

以 DP3 训练 `multi_grasp` 为例。安装 `dexmani_sim`，将示教放在 `robot_data/dexmani_sim/multi_grasp.zarr`，并准备该任务的评测种子池。 [仿真数据准备](https://github.com/haoyangzhanglab/dexmani_sim) · [Zarr 格式](docs/仿真数据集格式.md) · [评测种子](docs/仿真评测机制.md#运行评测)

```bash
RUN=experiments/train/dp3/multi_grasp/run01
bash scripts/training/train.sh dp3 task_name=multi_grasp hydra.run.dir="$RUN"
bash scripts/eval/evaluate.sh --checkpoint "$RUN/checkpoints/latest.pt" --episodes 100
```

新实验使用新的 `RUN` 目录。要沿用原数据和训练进度，在 `policy` 环境运行 `python -m dexmani_policy.training.resume --run "$RUN"`。

### DexJoCo

将导出的示教放在 `robot_data/dexjoco/<task>.zarr`。在 `dexmani_policy/configs/` 下新建配方，`defaults` 依次引用 `dp` 或 `dp3`、`eval/dexjoco` 和 `_self_`。训练时将配方名和 `task_name=<task>` 传给 `train.sh`。评测使用与数据导出相同的 DexJoCo 提交，并设置 `MUJOCO_GL=egl`。 [DexJoCo 示教导出与评测](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md)

## 策略配置

| 配方 | 本仓库采用的方法 | 官方论文 | 官方代码仓库 |
|---|---|---|---|
| `dp` | RGB 扩散策略 | [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) |
| `dp3` | 点云扩散策略 | [3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations](https://arxiv.org/abs/2403.03954) | [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| `r3d` | 预训练三维表征 | [R3D: Revisiting 3D Policy Learning](https://arxiv.org/abs/2604.15281) | [Wushr-Lance/R3D-Policy](https://github.com/Wushr-Lance/R3D-Policy) |
| `maniflow` | 流匹配与一致性训练 | [ManiFlow: A General Robot Manipulation Policy via Consistency Flow Training](https://arxiv.org/abs/2509.01819) | [allenai/maniflow](https://github.com/allenai/maniflow) |
| `sat` | 按关节生成轨迹 | [Structural Action Transformer for 3D Dexterous Manipulation](https://arxiv.org/abs/2603.03960) | [XiaohanLei/SAT](https://github.com/XiaohanLei/SAT) |
| `dqrise` | 离散手姿码本 | [Learning Dexterous Manipulation with Quantized Hand State](https://arxiv.org/abs/2509.17450) | [rise-policy/DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| `dexlatent` | 采用 XHand 连续手姿先验 | [Cross-Hand Latent Representation for Vision-Language-Action Models](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Cross-Hand_Latent_Representation_for_Vision-Language-Action_Models_CVPR_2026_paper.html) | [EmptyBlueBox/DexLatent](https://github.com/EmptyBlueBox/DexLatent) |
| `afro` | 场景动力学预训练 | [Bootstrap Dynamic-Aware 3D Visual Representation for Scalable Robot Learning](https://arxiv.org/abs/2512.00074) | [KolaKivy/AFRO](https://github.com/KolaKivy/AFRO) |
| `cordvip` | 手物接触与协调表征 | [CordViP: Correspondence-based Visuomotor Policy for Dexterous Manipulation in Real-World](https://arxiv.org/abs/2502.08449) | [xuanxuanzzzii/cordvip](https://github.com/xuanxuanzzzii/cordvip) |
| `adaptac` | 未来接触力引导动作 | [Adaptive Visuo-Tactile Fusion with Predictive Force Attention for Dexterous Manipulation](https://arxiv.org/abs/2505.13982) | [kingchou007/adaptac-dex](https://github.com/kingchou007/adaptac-dex) |

**本仓库配方**

- `flowmatch` 是 19 维关节空间的流匹配基线。可选的手臂与手部分解模式借鉴了 DeCAL 的动作表示。[本地配方](dexmani_policy/configs/flowmatch.yaml) · [DeCAL: Towards Physically-Grounded Dexterous Vision-Language-Action Models via Contact-Aware Latent Co-Imagination](https://arxiv.org/abs/2609.09119) · [AureleoPKU/DeCAL](https://github.com/AureleoPKU/DeCAL)
- `interaction_flow` 是**自研实验策略，交互分支尚未显示稳定收益**。在仿真倒水任务上，使用 50k EMA 权重时，完整版与 Scene + State 基线的开发集成功率分别为 54% 和 66%，独立确认集分别为 60% 和 56%（每集 100 场，确认集配对检验 p = 0.627）。目前仅评估了一个训练种子。[本地实现](dexmani_policy/agents/policies/interaction_flow.py) · [训练曲线与闭环结果](docs/InteractionFlow.md#倒水实验)

## 文档

- 修改实验与准备数据　[项目架构](docs/项目架构.md) · [示教数据格式](docs/仿真数据集格式.md)
- 理解策略　[触觉与交互建模](docs/触觉与交互建模.md) · [手部动作表示](docs/手部动作表示.md)
- 查看 `pour` 的训练曲线、各 checkpoint 与权重的成功率及失败分析　[InteractionFlow 实验报告](docs/InteractionFlow.md#倒水实验)
- 运行实验　[预训练权重](data/README.md) · [观测预训练](docs/观测预训练.md) · [仿真评测与选模](docs/仿真评测机制.md) · [SSH 远程训练](docs/SSH服务器训练部署.md)
