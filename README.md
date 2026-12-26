# DexMani Policy

DexMani Policy 是面向机械臂与灵巧手协同操作的模仿学习框架，支持在 DexManiSim 和 DexJoCo 上进行闭环评测。

## 项目架构

[数据模块](dexmani_policy/datasets/)在每条示教内对齐观测与动作。[策略](dexmani_policy/policies/)根据最近几帧观测预测一段动作序列，核心设计分为三个部分。

| 研究组件 | 主要设计 |
| --- | --- |
| [观测编码](dexmani_policy/models/obs/) | 将 RGB 图像或点云与机器人本体状态融合。DP3 提取全局点云特征，ManiFlow 保留逐点特征，CordViP 显式建模手与物体的交互。 |
| [动作表示](dexmani_policy/models/action/representations/) | FlowMatch 直接建模连续动作，DQ-RISE 用手姿在有序码本中的位置表示手部动作，CoLA-Flow 将动作片段编码为连续潜变量。 |
| [轨迹网络](dexmani_policy/models/action/backbones/)与[生成方法](dexmani_policy/models/action/denoising/) | Diffusion Policy 用时序 U-Net 逐步去噪，ManiFlow 用 DiT-X 学习速度场，HanToken 一次预测腕部与手指的整段轨迹。 |

[训练模块](dexmani_policy/training/)支持直接训练策略，也可以先[预训练](dexmani_policy/training/pretrain/)观测编码器或动作表示。[闭环评测](dexmani_policy/evaluation/)通过[部署接口](dexmani_policy/deployment.py)获取物理动作，执行前几步后根据新观测重新规划。

## 策略与论文

部分策略针对本项目的任务做了适配。DQ-RISE 将原论文的手姿码本与 DiT-X 流匹配结合，HanToken 将双臂策略的腕部与手指解码方式用于单臂操作。

| 本仓库实现 | 论文 | 官方仓库 |
| --- | --- | --- |
| [Diffusion Policy](dexmani_policy/policies/dp.py) | [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137) | [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) |
| [DP3](dexmani_policy/policies/dp3.py) | [3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations](https://arxiv.org/abs/2403.03954) | [YanjieZe/3D-Diffusion-Policy](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [CordViP](dexmani_policy/policies/cordvip.py) | [CordViP: Correspondence-based Visuomotor Policy for Dexterous Manipulation in Real-World](https://arxiv.org/abs/2502.08449) | [xuanxuanzzzii/cordvip](https://github.com/xuanxuanzzzii/cordvip) |
| [ManiFlow](dexmani_policy/policies/maniflow.py) | [ManiFlow: A General Robot Manipulation Policy via Consistency Flow Training](https://arxiv.org/abs/2509.01819) | [geyan21/ManiFlow_Policy](https://github.com/geyan21/ManiFlow_Policy) |
| [DQ-RISE](dexmani_policy/policies/dqrise.py) | [Learning Dexterous Manipulation with Quantized Hand State](https://arxiv.org/abs/2509.17450) | [rise-policy/DQ-RISE](https://github.com/rise-policy/DQ-RISE) |
| [CoLA-Flow](dexmani_policy/policies/cola_flow.py) | [CoLA-Flow Policy: Temporally Coherent Imitation Learning via Continuous Latent Action Flow Matching for Robotic Manipulation](https://arxiv.org/abs/2601.23087) | 暂未找到可核实的官方仓库 |
| [SAT](dexmani_policy/policies/sat.py) | [Structural Action Transformer for 3D Dexterous Manipulation](https://arxiv.org/abs/2603.03960) | [XiaohanLei/SAT](https://github.com/XiaohanLei/SAT) |
| [HanToken](dexmani_policy/policies/hantoken.py) | [HanToken: Compact Visuomotor Policies for Bimanual Dexterous Imitation](https://arxiv.org/abs/2612.12561) | [YananZHOU5555/HanToken](https://github.com/YananZHOU5555/HanToken)（数据与仿真权重） |

### 本仓库的对照策略

- [FlowMatch](dexmani_policy/policies/flowmatch.py) 在连续动作空间用 DiT-X 做流匹配，作为 DQ-RISE 和 CoLA-Flow 的动作表示对照。方法见 [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)，作者团队的通用算法库见 [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching)。
- [SemGeoFlow](dexmani_policy/policies/semgeoflow.py) 保留 ManiFlow 的 DiT-X 和一致性训练目标，将逐点编码改为局部邻域编码。每个邻域用相对坐标描述几何结构，再以残差形式融入颜色信息。
