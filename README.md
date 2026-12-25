# DexMani Policy

DexMani Policy 用示教数据训练机械臂与灵巧手的协同操作策略。你可以在 [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) 和 [DexJoCo](https://github.com/haoyangzhanglab/dexjoco) 上用同一套流程比较观测编码、动作表示和轨迹生成方法。

[本地训练](#本地训练) · [SSH 远程训练](SSH服务器训练部署.md) · [策略配方](#策略配方) · [两阶段训练](#两阶段训练) · [评测与回放](#闭环评测与回放) · [消融实验](#消融实验与结果汇总) · [策略部署](#策略部署)

## 安装与数据准备

离线训练无需安装模拟器。推荐使用 Python 3.10，安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1。点云最远点采样和近邻分组还需要 PyTorch3D。以下命令均在仓库根目录执行。

```bash
python -m pip install -r requirements.txt -e .
```

每个任务的示教导出为一个 Zarr v2 目录。用 `task_name` 选择任务，数据另存时加 `zarr_path` 指定路径。

| 示教导出 | 默认路径示例 | 单臂本体状态 | 默认动作 |
| --- | --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/data_process/hdf5_to_zarr.py) | `robot_data/dexmani_sim/pour.zarr` | `joint_state`，19 维 | `action`，19 维关节目标 |
| [DexJoCo](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/water_plant.zarr` | `proprio`，23 维 | `action_rotvec`，22 维末端位姿与手指目标 |

XYZRGB 配方将每个点或点云块的特征与[同帧本体状态](dexmani_policy/models/obs/proprio.py)拼接，点云中的 RGB 值域应为 `[0, 1]`。图像策略 `dp` 默认从头训练 ResNet-18，也可选用 [DINO 预训练权重](data/README.md)。

## 本地训练

**DexManiSim · DP3**　从 Pour 任务中选取最多 100 条示教。每次新训练使用独立的实验目录 `RUN`。

```bash
RUN=experiments/dp3/pour/run01
python -m dexmani_policy.train --config-name=dp3 task_name=pour \
  dataset.max_train_episodes=100 hydra.run.dir="$RUN"
```

**DexJoCo · FlowMatch**　对支持两个环境的配方，加 `eval=dexjoco` 会同时切换示教路径、本体状态、动作标签和评测环境。

```bash
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch eval=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

- **预览配置**　在单次训练命令末尾加 `--cfg job --resolve`。
- **中断续训**　执行 `python -m dexmani_policy.resume --run "$RUN"`，从原实验的 `checkpoints/latest.pt` 恢复主策略、时序 VAE 或 CordViP 编码器。手姿 VQ-VAE 不支持续训。

## 策略配方

用 `--config-name` 选择配方。所有策略都使用本体状态，标为“两者”的配方默认使用 DexManiSim。

| 配方 | 环境 | 视觉特征 | 动作建模 |
| --- | --- | --- | --- |
| [`dp`](dexmani_policy/configs/dp.yaml) | 两者 | RGB 图像 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 条件扩散 |
| [`dp3`](dexmani_policy/configs/dp3.yaml) | 两者 | XYZ 全局特征 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 条件扩散 |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) | DexManiSim | 手部与物体点云 | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 用手物交互和臂手协同特征引导扩散 |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 两者 | XYZRGB 逐点特征 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 联合训练流匹配与一致性目标 |
| [`semgeoflow`](dexmani_policy/configs/semgeoflow.yaml) | 两者 | XYZ 局部几何与 RGB 残差 | 与 ManiFlow 共用[动作模型](dexmani_policy/configs/common/consistency_flow.yaml) |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 两者 | XYZRGB 逐点特征 | DiT-X 在连续动作空间做[流匹配](https://arxiv.org/abs/2210.02747) |
| [`sat`](dexmani_policy/configs/sat.yaml) | 两者 | XYZRGB 逐点特征 | [SAT](https://github.com/XiaohanLei/SAT) 将每个动作维度的整段轨迹编码为一个 token |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 两者 | XYZRGB 逐点特征 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 联合预测手臂轨迹和手姿在有序码本中的位置 |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | XYZRGB 逐点特征 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) 在动作片段的潜空间做流匹配 |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) | DexJoCo | XYZRGB 逐点特征 | [HanToken](https://aus.bot/research/hantoken/) 用腕部和手指 token 一次预测整段动作 |

在 DexManiSim 上，`dp`、`dp3`、`maniflow` 和 `semgeoflow` 也支持 `action_key=action_ee`，用末端位置、6D 旋转和手指关节目标表示动作。

## 两阶段训练

DQ-RISE 需要手姿码本，[CoLA-Flow](SSH服务器训练部署.md#两阶段训练) 需要时序 VAE，CordViP 可选用预训练编码器。`PRE` 表示第一阶段的输出目录。

| 主策略 | 第一阶段 `--config-name` | 第二阶段参数 |
| --- | --- | --- |
| `dqrise` · XHand | [`pretrain/vqvae_xhand`](dexmani_policy/configs/pretrain/vqvae_xhand.yaml) 或 [`pretrain/vqvae`](dexmani_policy/configs/pretrain/vqvae.yaml) | `initialization.codebook="$PRE/codebook.npz"` |
| `dqrise` · Allegro | [`pretrain/vqvae_allegro`](dexmani_policy/configs/pretrain/vqvae_allegro.yaml) | `eval=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| `cola_flow` | [`pretrain/temporal_vae`](dexmani_policy/configs/pretrain/temporal_vae.yaml) | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| `cordvip` | [`pretrain/cordvip`](dexmani_policy/configs/pretrain/cordvip.yaml) | `initialization.encoder="$PRE/encoder.pt"` |

**两个阶段使用相同的任务、示教划分和策略窗口。** DexJoCo 还需使用相同的随机化分组。

**DQ-RISE · XHand**　下例用 Bash 依次启动两个阶段。选满 100 条示教时，`vqvae_xhand` 用 90 条拟合码本、10 条选模，主策略使用全部 100 条。

```bash
PRE=experiments/pretrain/vqvae_xhand/pour/run01
RUN=experiments/dqrise/pour/run01
shared=(task_name=pour dataset.seed=42 dataset.max_train_episodes=100)

python -m dexmani_policy.train --config-name=pretrain/vqvae_xhand \
  "${shared[@]}" hydra.run.dir="$PRE" &&
python -m dexmani_policy.train --config-name=dqrise \
  "${shared[@]}" initialization.codebook="$PRE/codebook.npz" hydra.run.dir="$RUN"
```

**CordViP 接触监督**　预训练前运行以下命令生成 `robot_data/dexmani_sim/cordvip/pour.zarr`。主策略仍使用原始示教。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

## 闭环评测与回放

将 `RUN` 设为主策略目录。评测默认读取最新断点，优先使用 EMA 权重，用种子 `0 1 2` 各运行 50 回合。成功率和逐回合结果写入 `$RUN/eval/<评测目录>/result_details.json`。

以下假设模拟器仓库与本项目同级。`--action-steps 8` 表示每执行 8 步重新规划，省略时沿用训练配方。只需录像时加 `--video`。

**DexManiSim**　需要支持 CUDA 和 Vulkan 的 NVIDIA GPU。评测场景从场景池中无放回抽取，不能与训练或留出场景重叠。

```bash
python -m pip install -e ../dexmani_sim
RUN=experiments/dp3/pour/run01
python -m dexmani_policy.evaluate "$RUN" --action-steps 8
```

**回放单个回合**　以下沿用 DP3 的 `RUN`。先保存初始场景和实际动作，再导出 RGB、深度和点云。

```bash
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

**DexJoCo**　在 Conda 环境 `policy` 中安装两个项目。评测和回放都通过 `run_policy.sh` 启动。

```bash
conda activate policy
python -m pip install -e '../dexjoco/dexjoco[policy]'
RUN=experiments/flowmatch/water_plant/run01
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" --action-steps 8
```

## 消融实验与结果汇总

- **比较观测编码**　`maniflow` 与 `semgeoflow` 共用动作模型。`semgeoflow` 默认最多使用 80 条示教，比较时需为两者设定相同的 `dataset.max_train_episodes`。
- **比较动作表示**　在 DexJoCo 上，`flowmatch`、`dqrise` 和 `cola_flow` 共用[逐点编码器](dexmani_policy/models/obs/point_token.py)和 [DiT-X 配置](dexmani_policy/configs/common/dit_flow.yaml)，分别使用连续动作、手姿码本和时序潜变量。

主表实验每个任务用 100 条示教，固定 `dataset.seed=42`，用三个训练种子各训练 50,000 步，每批 128 个窗口。单独记录动作重复次数。两阶段策略固定第一阶段权重。评测最终断点时统一场景、评测种子、回合数和重规划间隔。

以下比较 DP3 的两种[点云编码器](dexmani_policy/policies/dp3.py)，共训练 6 个模型。

```bash
ROOT=experiments/pour_encoder/run01
python -m dexmani_policy.train -m --config-name=dp3 task_name=pour \
  dataset.max_train_episodes=100 dataset.seed=42 training.seed=0,1,2 \
  policy.encoder.encoder_type=dp3,idp3 hydra.sweep.dir="$ROOT"

for run in "$ROOT"/[0-9]*; do
    python -m dexmani_policy.evaluate "$run" --action-steps 8 --output-dir "$run/eval/paper"
done
python -m dexmani_policy.evaluation.summarize "$ROOT" --eval paper \
  --by policy.encoder.encoder_type > "$ROOT/results.csv"
```

每个模型先对评测种子取平均。`results.csv` 汇总跨训练种子的平均成功率 `success_pct`（%）和样本标准差 `train_std_pp`（百分点）。

## 策略部署

用 [`policy = load_policy(RUN)`](dexmani_policy/deployment.py) 加载一次策略。每回合开始时调用 `policy.reset_episode(seed=0)` 并清空历史。按 `policy.info.observation_fields` 组织最近 `policy.info.n_obs_steps` 帧，不足时复制首帧。

`obs[t]` 对应执行 `action[t]` 前的观测。`policy.predict(history)` 从当前时刻起返回 `horizon - n_obs_steps + 1` 步物理动作。以 DP3 为例，输入最近 2 帧，预测 15 步，按 `policy.info.control_dt_s` 执行前 8 步后重新规划。

**真机执行前须核对动作模式、坐标系、单位、关节顺序和控制周期。** 使用点云时，确认相机标定、点云坐标系和颜色范围与训练一致。
