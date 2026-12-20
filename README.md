# DexMani Policy

DexMani Policy 从示教中学习机械臂与灵巧手的协同操作。项目在 [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) 和 [DexJoCo](https://github.com/haoyangzhanglab/dexjoco) 上提供统一的离线训练与闭环评测流程，便于比较**观测编码、动作表示和轨迹生成方法**。

[整体架构](#整体架构) · [策略配方](#策略配方) · [安装与数据准备](#安装与数据准备) · [本地训练](#本地训练) · [SSH 远程训练](SSH服务器训练部署.md) · [闭环评测](#闭环评测与回放) · [消融实验](#消融实验与结果汇总) · [部署](#策略部署)

## 整体架构

[训练入口](dexmani_policy/train.py)按 Hydra 配方组装数据集和策略。训练时，观测历史提供条件，示教动作提供监督。部署时，策略预测一段动作，控制器执行前几步后用新观测重新规划。

```mermaid
flowchart LR
    D["示教回合"] --> W["回合内采样窗口"]
    W -->|观测历史| E["观测编码器"]
    E -->|条件特征| A["动作模型"]
    W -->|动作标签| L["训练损失"]
    A -->|训练预测| L
    A -->|推理解码| P["物理动作序列"]
    P -->|执行前几步| R["模拟器或机器人"]
    R -->|更新观测历史| E
```

| 核心模块 | 职责 |
| --- | --- |
| [数据集](dexmani_policy/datasets) | 按示教来源划分训练集和留出集，在回合内对齐观测与动作，只用训练集拟合归一化参数 |
| [策略](dexmani_policy/policies) | 组合[观测编码器](dexmani_policy/models/obs)和[动作模型](dexmani_policy/models/action)，定义训练目标及物理动作的编码与解码 |
| [训练](dexmani_policy/training) | [构建策略](dexmani_policy/models/build.py)并优化，保存配方、模型、归一化参数和续训所需的状态 |
| [部署](dexmani_policy/deployment.py)与[评测](dexmani_policy/evaluation) | 从断点恢复策略，按控制周期执行动作，在模拟器中统计任务成功率 |

**时间对齐**　`obs[t]` 是执行 `action[t]` 前的观测。以 DP3 为例，`n_obs_steps=2`，`horizon=16`，训练输入是 `t−1` 和 `t` 两帧，动作标签覆盖 `t−1` 至 `t+14`。推理返回从 `t` 开始的 15 步动作。默认 `n_action_steps=8`，因此在 `t+8` 重新规划。

## 策略配方

用 `--config-name` 选择[配方](dexmani_policy/configs)。标为“两者”的配方默认使用 DexManiSim，添加 `eval=dexjoco` 会同时切换示教路径、本体状态、动作表示和评测环境。

| 配方 | 环境 | 观测特征 | 动作生成 |
| --- | --- | --- | --- |
| [`dp`](dexmani_policy/configs/dp.yaml) | 两者 | RGB，默认从头训练 ResNet18 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 动作扩散 |
| [`dp3`](dexmani_policy/configs/dp3.yaml) | 两者 | XYZ 点云全局特征 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 动作扩散 |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) | DexManiSim | 手部与物体点云的交互特征 | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 动作扩散 |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 两者 | XYZRGB 逐点特征 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 联合学习流匹配与一致性目标 |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 两者 | 语义点云 | DiT-X 在连续动作空间做[流匹配](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/configs/sat.yaml) | 两者 | 语义点云 | [SAT](https://github.com/XiaohanLei/SAT) 将每个动作维度的整段轨迹编码为一个 token |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 两者 | 语义点云 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 联合生成手臂轨迹和手姿在有序码本中的位置 |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | 语义点云 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) 用时序 VAE 压缩动作片段，在潜空间做流匹配 |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) | DexJoCo | 语义点云 | [HanToken](https://aus.bot/research/hantoken/) 分别编码腕部和手指状态，一次前向预测整段动作 |

所有主策略都使用本体状态。选择实验基线时，可按研究问题缩小范围。

- **观测编码**　`dp` 与 `dp3` 共享[扩散模型配置](dexmani_policy/configs/common/diffusion.yaml)，分别使用 RGB 和点云。若只比较点云编码器，可直接做 [DP3 消融实验](#消融实验与结果汇总)。
- **动作表示**　`flowmatch`、`dqrise` 和 `cola_flow` 共享[语义点云编码](dexmani_policy/configs/common/semantic_point.yaml)和 [DiT-X 配置](dexmani_policy/configs/common/dit_flow.yaml)。在 DexJoCo 上可比较连续动作、手姿码本和时序潜变量。

## 安装与数据准备

以下命令均在仓库根目录执行。推荐 Python 3.10。先安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再安装项目依赖。使用最远点采样或近邻分组时还需安装匹配的 PyTorch3D。离线训练无需安装模拟器。

```bash
python -m pip install -r requirements.txt -e .
```

**示教**　按下表链接导出 Zarr v2 示教，每个任务一个目录。训练时用 `task_name` 选择任务，示教存放在其他位置时用 `zarr_path` 指定路径。

| 环境与导出方法 | 示例路径 | 本体状态 | 默认动作 |
| --- | --- | --- | --- |
| [DexManiSim · xArm7 + XHand](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/data_process/hdf5_to_zarr.py) | `robot_data/dexmani_sim/pour.zarr` | `joint_state`，19 维 | `action`，19 维关节目标 |
| [DexJoCo · Panda + Allegro](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/water_plant.zarr` | `proprio`，23 维 | `action_rotvec`，22 维末端位姿与手指目标 |

DexManiSim 的 `dp`、`dp3` 和 `maniflow` 还支持 `action_key=action_ee`，使用末端位置、6D 旋转和手指关节目标。

**语义点云**　[编码器](dexmani_policy/models/obs/fusion/semantic_point.py)将局部点云的中心投影到同步的 RGB 图像，融合对应位置的 DINO 特征与局部几何特征。`camera_intrinsic` 应对应 RGB 原图，`camera_extrinsic` 将点云坐标变换到 OpenCV 相机坐标系。默认使用冻结的 [DINOv3 ViT-S/16](data/README.md)。

## 本地训练

每次实验用独立的 `RUN` 目录保存配置、指标和断点，续训、评测和部署都沿用该目录。[主策略](dexmani_policy/configs/common/train.yaml)默认训练 50,000 步。只查看最终配置时，在单次训练命令末尾加 `--cfg job --resolve`。

**DexManiSim · DP3**　从 Pour 任务中选取最多 100 条示教，无需下载视觉权重。

```bash
RUN=experiments/dp3/pour/run01
python -m dexmani_policy.train --config-name=dp3 task_name=pour \
  dataset.max_train_episodes=100 hydra.run.dir="$RUN"
```

**DexJoCo · FlowMatch**　使用 Water Plant 任务的语义点云和本体状态。

```bash
./scripts/download_pretrained.sh dinov3
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch eval=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

**断点续训**　训练中断后，运行 `python -m dexmani_policy.resume --run "$RUN"` 从最新断点恢复模型、优化器和训练进度。若同一份示教已迁移，可加 `--zarr-path` 指定新位置。

### 两阶段训练

DQ-RISE 和 CoLA-Flow 先学习动作表示，CordViP 可选用预训练的观测编码器。用同一训练入口分别运行两个配方，将第一阶段的输出目录记为 `PRE`，主策略目录记为 `RUN`。

| 主策略 | 第一阶段 `--config-name` | 第二阶段加载参数 |
| --- | --- | --- |
| `dqrise` · XHand | `pretrain/vqvae` 或 `pretrain/vqvae_xhand` | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro | `pretrain/vqvae_allegro` | `eval=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | `pretrain/temporal_vae` | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip` | `pretrain/cordvip` | `initialization.encoder="$PRE/encoder.pt"` |

第一阶段拟合和选模用到的示教都计入实验预算，默认须来自主策略训练集。CoLA-Flow 两个阶段还须使用相同的动作窗口，见[完整训练示例](SSH服务器训练部署.md#语义点云与两阶段训练)。

CordViP 使用接触损失时，先从原始示教[生成接触标签](dexmani_policy/datasets/preprocess/contact_map.py)。以下命令生成 `robot_data/dexmani_sim/cordvip/pour.zarr`，仅供第一阶段使用。主策略仍读取原始示教。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

**真机示教**请从同一份含动作监督的 Zarr 生成接触标签，或用 `model.contact_loss_weight=0` 直接预训练。两阶段按主策略窗口过滤短段，修改主策略窗口时同步调整预训练的 `dataset.policy_window`。加载编码器时会核对共用录制的 Raw 行区间和物体位姿标注。更改标注后须重新生成相关标签并预训练。

## 闭环评测与回放

将 `RUN` 设为本地训练或[从服务器取回](SSH服务器训练部署.md#从上传到取回)的主策略目录。[评测器](dexmani_policy/evaluate.py)默认加载 `$RUN/checkpoints/latest.pt`，训练启用 EMA 时使用 EMA 权重。以下假设模拟器仓库与本项目同级，安装命令只需执行一次。

**DexManiSim**　需要支持 CUDA 和 Vulkan 的 NVIDIA GPU。评测从场景池中无放回抽样。若抽中训练集、留出集或同任务预训练用过的场景，评测会报错。

```bash
python -m pip install -e ../DexMani_Sim
python -m dexmani_policy.evaluate "$RUN"
```

**DexJoCo**　使用 `rand_obj`，每回合随机化物体布局。将两个项目安装在 Conda 环境 `policy` 中，评测和回放均通过 `run_policy.sh` 启动。

```bash
conda activate policy
python -m pip install -e '../dexjoco/dexjoco[policy]'
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN"
```

默认使用评测种子 `0 1 2`，每个种子 50 回合。成功率和逐回合结果写入 `$RUN/eval/<评测目录>/result_details.json`。用 `--action-steps` 调整每次重规划前执行的动作步数。

**回放**　只需视频时加 `--video`。若要事后导出 RGB、深度或点云，评测时加 `--save-replay` 记录初始条件和实际执行的动作。以下示例在 DexManiSim 中评测并[回放](dexmani_policy/replay_eval.py)一个回合。

```bash
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

## 消融实验与结果汇总

固定 `dataset.seed`、示教数量和留出数量，改变 `training.seed` 做独立重复。各组使用相同的评测种子、回合数和重规划间隔。以下比较 DP3 的两种点云编码器，每种训练三个模型。

```bash
ROOT=experiments/pour_encoder/run01
python -m dexmani_policy.train -m --config-name=dp3 task_name=pour \
  dataset.max_train_episodes=100 dataset.seed=42 training.seed=0,1,2 \
  policy.encoder.encoder_type=dp3,idp3 hydra.sweep.dir="$ROOT"

for run in "$ROOT"/[0-9]*; do
    python -m dexmani_policy.evaluate "$run" --output-dir "$run/eval/paper"
done
./scripts/summarize.sh "$ROOT" --eval paper --by policy.encoder.encoder_type > "$ROOT/results.csv"
```

[汇总程序](dexmani_policy/evaluation/summarize.py)先计算每个模型在各评测种子上的平均成功率，再按编码器类型分组。`success_pct` 是跨训练种子的平均成功率（%），`train_std_pp` 是跨训练种子的样本标准差（百分点）。

## 策略部署

自定义控制循环与评测器共用[部署接口](dexmani_policy/deployment.py)。策略只需加载一次。每回合开始时清空观测历史并调用 `reset_episode`。

```python
from dexmani_policy.deployment import load_policy

policy = load_policy("experiments/dp3/pour/run01")
policy.reset_episode(seed=0)
```

每次重规划时执行以下步骤。

1. 按 `policy.info.observation_fields` 收集观测，按时间顺序堆叠最近 `policy.info.n_obs_steps` 帧。历史不足时复制首帧。
2. 调用 `policy.predict(history)`，得到形状为 `[future_steps, control_action_dim]` 的物理动作序列。
3. 以 `policy.info.control_dt_s` 秒为控制周期，执行前 `policy.info.n_action_steps` 步，更新观测并重新规划。

**真机执行前须核对动作模式、坐标系、单位、关节顺序和控制周期。** 使用语义点云时还须确认 RGB 原图分辨率与训练一致，标定与当前相机匹配。
