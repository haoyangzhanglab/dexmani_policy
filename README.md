# DexMani Policy

## 项目定位

DexMani Policy 是面向机械臂与灵巧手协同操作的模仿学习研究代码库，服务于 RA-L / IROS 论文的方法开发与实验。

策略根据最近几帧的视觉观测和机器人状态预测一段动作序列。项目重点研究**观测编码、动作表示和轨迹生成**对操作表现的影响，支持在 DexManiSim、DexJoCo 和 DexMani Twin 中进行闭环评测。

## 整体架构

1. **示教数据。** [数据模块](dexmani_policy/datasets/)按示教来源划分训练集和验证集，在每条示教内截取时间窗口，将最后一帧观测与当前动作对齐。
2. **策略训练。** [策略](dexmani_policy/policies/)组合[观测编码器](dexmani_policy/models/obs/)与[动作模型](dexmani_policy/models/action/)，定义动作表示和训练目标。[训练模块](dexmani_policy/training/)支持直接训练策略，也支持先[预训练](dexmani_policy/training/pretrain/)观测编码器或动作表示。
3. **闭环评测。** [部署接口](dexmani_policy/deployment.py)返回从当前时刻开始、以物理单位表示的动作序列。[评测模块](dexmani_policy/evaluation/)执行前若干步，再用最新观测重新规划。

以 **FlowMatch** 为例，[默认配置](dexmani_policy/configs/flowmatch.yaml)使用 2 帧观测和 16 步动作窗口。[策略](dexmani_policy/policies/flowmatch.py)融合点云与机器人状态，通过流匹配生成动作。窗口中的第 2 步对应当前时刻，因此[推理时](dexmani_policy/policies/base.py)返回第 2 至第 16 步共 15 步动作，默认执行其中的前 8 步后重新规划。

### 训练与续训

用 `python -m dexmani_policy.train --config-name dp3 task_name=pour` 启动训练。策略用 `training.total_steps` 指定总更新步数。加上 `+max_updates=100` 可以先跑 100 步，学习率仍按完整训练计划变化。用 `python -m dexmani_policy.resume --run RUN_DIR` 从 `checkpoints/latest.pt` 继续。

预训练用 `training.num_epochs` 指定轮数。CordViP 训练完成后若缺少 `encoder.pt`，再次运行上述续训命令即可从最终断点补导出。CoLA-Flow 直接加载训练完成的时序 VAE 断点。手姿 VQ-VAE 导出 `codebook.npz`，不支持中途续训。

### 闭环评测

评测从 checkpoint 读取训练时的[平台配置](dexmani_policy/configs/platform/)。用单个 episode 检查推理和录像时，可以运行 `python -m dexmani_policy.evaluate RUN_DIR --eval-seeds 0 --episodes-per-seed 1 --video`。

- DexManiSim 从任务的固定场景池中无放回抽样。
- DexJoCo 使用 `bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate RUN_DIR` 启动。每组连续重置同一个环境，可用 `--blend-actions` 融合相邻动作序列的重叠部分。
- DexMani Twin 使用 `../dexmani_twin/.venv` 独立启动 Isaac Lab，项目路径可由 `DEXMANI_TWIN_ROOT` 指定。`--visual-randomization` 在保持场景布局的同时改变桌面和光照。

`--save-replay` 保存初始场景和控制序列。DexManiSim 和 DexJoCo 支持用 `python -m dexmani_policy.replay_eval --eval-dir EVAL_DIR --eval-seed 0 --episode-index 0` 导出标定后的传感器数据。

### 策略一览

下表概括各策略在本仓库中的实现。策略名链接到源码，同名 YAML 文件位于 [configs/](dexmani_policy/configs/)。

| 策略 | 核心设计 | 参考 |
| --- | --- | --- |
| [Diffusion Policy](dexmani_policy/policies/dp.py) | 融合 RGB 图像与机器人状态，用时序 U-Net 对动作序列逐步去噪 | [论文](https://arxiv.org/abs/2303.04137) · [代码](https://github.com/real-stanford/diffusion_policy) |
| [HivePolicy](dexmani_policy/policies/hive_policy.py) | 用 GR00T DiT 融合单帧 DINOv2 或 DINOv3 图像块特征与状态 token，通过流匹配生成动作序列 | [论文](https://arxiv.org/abs/2611.30813) · [代码](https://github.com/KolaKivy/HIVE-Bench) |
| [GAP](dexmani_policy/policies/gap.py) | 融合 DINOv3、Pi3 和关节状态，联合预测动作序列与未来几何特征。训练前需[提取特征](data/README.md#gap) | [论文](https://arxiv.org/abs/2602.23814) · [代码](https://github.com/Chongyang-99/GAP) |
| [DP3](dexmani_policy/policies/dp3.py) | 将每帧点云汇聚为全局特征，与机器人状态共同引导动作去噪 | [论文](https://arxiv.org/abs/2403.03954) · [代码](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [CordViP](dexmani_policy/policies/cordvip.py) | 分别编码手部和物体点云，支持用关节预测和接触监督预训练编码器 | [论文](https://arxiv.org/abs/2502.08449) · [代码](https://github.com/xuanxuanzzzii/cordvip) |
| [ManiFlow](dexmani_policy/policies/maniflow.py) | 用 DiT-X 读取逐点特征，联合训练流匹配和一致性目标 | [论文](https://arxiv.org/abs/2509.01819) · [代码](https://github.com/geyan21/ManiFlow_Policy) |
| [SemGeoFlow](dexmani_policy/policies/semgeoflow.py) | 沿用 ManiFlow 的动作网络与训练目标，改用局部几何、颜色残差和帧内空间注意力 | 本项目对照策略 |
| [FlowMatch](dexmani_policy/policies/flowmatch.py) | 在连续动作空间做流匹配，作为手姿量化和动作片段压缩的对照 | [流匹配论文](https://arxiv.org/abs/2210.02747) · [算法库](https://github.com/facebookresearch/flow_matching) |
| [DQ-RISE](dexmani_policy/policies/dqrise.py) | 用有序码本中的位置表示手姿，与手臂轨迹一起生成 | [论文](https://arxiv.org/abs/2509.17450) · [代码](https://github.com/rise-policy/DQ-RISE) |
| [CoLA-Flow](dexmani_policy/policies/cola_flow.py) | 用时序 VAE 压缩动作片段，在潜空间做流匹配 | [论文](https://arxiv.org/abs/2601.23087) |
| [SAT](dexmani_policy/policies/sat.py) | 将每个动作维度的整段轨迹作为一个 token，建模各维度之间的关系 | [论文](https://arxiv.org/abs/2603.03960) · [代码](https://github.com/XiaohanLei/SAT) |
| [HanToken](dexmani_policy/policies/hantoken.py) | 一次前向计算直接预测单臂腕部和手指轨迹 | [论文](https://arxiv.org/abs/2612.12561) · [数据与权重](https://github.com/YananZHOU5555/HanToken) |

## 代码风格

- **贴近算法。** 按公式和数据流组织代码，让变量名体现物理含义。自定义名称默认不加前导下划线，Python 特殊方法和框架约定除外。
- **按需复用。** 策略负责组合模型和定义训练目标，网络与动作表示放在 [models/](dexmani_policy/models/)。只在能降低复杂度时提取公共实现。
- **配置只有一个来源。** 在 Hydra 配置中定义参数，构建模型后将实际配置随 checkpoint 保存，续训和推理直接读取。
- **保留必要检查。** 优先防止示教泄漏、时间或坐标错位、数值异常和错误物理动作。普通错误交给 Python、PyTorch、NumPy 和 Hydra 处理。
