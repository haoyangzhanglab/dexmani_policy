# DexMani Policy

DexMani Policy 是面向机械臂与灵巧手协同操作的模仿学习框架，支持在 DexManiSim 和 DexJoCo 上进行闭环评测。

## 项目架构

[数据模块](dexmani_policy/datasets/)在每条示教内对齐观测与动作。[策略](dexmani_policy/policies/)根据最近几帧观测预测一段动作序列，核心设计分为三个部分。

| 研究组件 | 主要设计 |
| --- | --- |
| 观测编码 | [DP3](dexmani_policy/policies/dp3.py) 拼接每帧的全局点云特征与机器人状态，[SemGeoFlow](dexmani_policy/policies/semgeoflow.py) 在每帧内做局部区域间的注意力计算，再为每个区域附加状态。 |
| [动作表示](dexmani_policy/models/action/representations/) | FlowMatch 直接建模连续动作，DQ-RISE 用手姿在有序码本中的位置表示手部动作，CoLA-Flow 将动作片段编码为连续潜变量。 |
| [轨迹网络](dexmani_policy/models/action/backbones/)与[生成方法](dexmani_policy/models/action/denoising/) | Diffusion Policy 用时序 U-Net 逐步去噪，ManiFlow 用 DiT-X 学习速度场，HanToken 一次预测腕部与手指的整段轨迹。 |

[训练模块](dexmani_policy/training/)支持直接训练策略，也可以先[预训练](dexmani_policy/training/pretrain/)观测编码器或动作表示。[闭环评测](dexmani_policy/evaluation/)通过[部署接口](dexmani_policy/deployment.py)获取物理动作，执行前几步后根据新观测重新规划。

## 调参与新增策略

每个策略从两个同名文件读起。[configs/flowmatch.yaml](dexmani_policy/configs/flowmatch.yaml) 给出 FlowMatch 的窗口、增强、网络和训练参数，[policies/flowmatch.py](dexmani_policy/policies/flowmatch.py) 展示点云编码器、动作网络和损失函数如何组合。

单个策略的默认参数直接在它的 YAML 中调整。`common/` 保留通用运行设置，`platform/` 最后应用平台配置，例如 DexJoCo 会把状态切换为 `proprio` 并关闭关节噪声。

**做消融**时先查看合并后的配置。下面的命令把整只手的误差计为一个维度，去掉 `--cfg job --resolve` 即可训练。

```bash
python -m dexmani_policy.train --config-name flowmatch policy.hand_loss_as_one=true --cfg job --resolve
```

汇总这组实验时可用 `python -m dexmani_policy.evaluation.summarize experiments/flowmatch --by policy.hand_loss_as_one`。同一组内除训练种子外的实验配置须一致，历史记录与当前配置分开汇总。

只比较执行步数时，在评测中用 `--action-steps`。对于损失中未屏蔽填充帧的策略，训练时修改 `n_action_steps` 还会改变可采样的示教窗口。

**使用预训练组件**时，`--cfg job --resolve` 显示读取权重前的配置。训练目录的 `config.yaml` 和 checkpoint 的 `effective_config` 记录初始化后实际使用的参数。

- DP 在 [dp.yaml](dexmani_policy/configs/dp.yaml) 里用 `vision` 选择视觉骨干。默认从头训练 `resnet18`，换用 `resnet18_imagenet`、`dinov2` 或 `dinov3` 时默认冻结骨干。DINO 权重按[下载说明](data/README.md)准备。
- DQ-RISE 从 `initialization.codebook` 读取手姿原型和手部归一化参数。`normalization.action` 控制手臂的归一化，默认用 `limits`。XHand 选码用的示教计入策略的训练预算。
- CoLA-Flow 的动作归一化由[时序 VAE 预训练](dexmani_policy/configs/pretrain/temporal_vae.yaml)决定。比较不同归一化方式时，分别训练 VAE，再用 `initialization.action_vae` 指定对应的 checkpoint。
- CordViP 从头训练时使用本次配置拟合观测归一化。指定 `initialization.encoder` 后，点云和关节状态沿用 `encoder.pt` 中的方式和统计量，动作仍按本次训练示教拟合。

时序 VAE 和 CordViP 编码器预训练用 `training.num_epochs` 设置轮数。训练开始时按每轮完整批次数换算成 `training.total_steps`，续训直接沿用保存的步数和学习率计划。

**调整 DP 视觉编码器**时，共用参数在 `policy.encoder.rgb`，骨干专属参数在 `vision_options` 对应条目中。比如 ResNet18 采用 `policy.encoder.rgb.readout=spatial_softmax` 时，可用 `vision_options.resnet18.architecture.num_keypoints=16` 调整关键点数量。

`policy.encoder.rgb.tune_mode=freeze` 只冻结视觉骨干，`optimizer.obs_lr=0` 会连同状态分支和投影层一起冻结。下方命令只显示所选骨干的参数。

```bash
python -m dexmani_policy.train --config-name dp vision=dinov2 policy.encoder.rgb.tune_mode=lora --cfg job --resolve --package policy.encoder.rgb
```

**新增策略**时，如果沿用现有观测和动作字段，可以复制最接近的方法的 YAML 和 Python 文件。修改类名、`policy_name` 和 `policy._target_`，若有专用初始化函数，同步修改 `initialization._target_`。例如新增 `geoflow.yaml` 和 `geoflow.py` 后，直接用 `--config-name geoflow` 选中，无需注册。

- 单个策略的观测融合直接写在策略文件内，参考 [DP3](dexmani_policy/policies/dp3.py) 的 `PointStateEncoder`。`models/obs/` 提供 [PointNet](dexmani_policy/models/obs/pointcloud/pointnet.py) 等基础网络、多个策略共用的[逐点编码器](dexmani_policy/models/obs/point_tokens.py)和预训练与策略共用的 [CordViP 编码器](dexmani_policy/models/obs/cordvip.py)。
- `DenoisingPolicy` 复用整段训练和采样，改动作表示时可参考 [DQ-RISE](dexmani_policy/policies/dqrise.py) 的 `encode_actions` 和 `decode_actions`。
- 直接回归动作可参考 [HanToken](dexmani_policy/policies/hantoken.py)，继承 `BasePolicy` 并实现 `forward` 和 `predict_action`。预测从最后一帧观测对应的动作开始，返回物理量，形状为 `[B, horizon - n_obs_steps + 1, action_dim]`。
- 优化器分别管理 `obs_encoder` 和 `action_decoder` 的参数。需要加载预训练组件时，在策略文件中定义初始化函数并设置 `initialization._target_`。续训和推理直接从 checkpoint 恢复。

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
