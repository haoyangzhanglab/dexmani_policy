# DexMani Policy

用示教数据训练机械臂与灵巧手的协同操作策略，在 DexManiSim 和 DexJoCo 上比较观测编码、动作表示和轨迹生成方法。

[本地训练](#本地训练) · [SSH 远程训练](SSH服务器训练部署.md) · [策略配方](#策略配方) · [两阶段训练](#两阶段训练) · [评测与回放](#闭环评测与回放) · [消融实验](#消融实验与结果汇总)

## 安装与数据准备

离线训练无需安装模拟器。推荐在 Python 3.10 环境中安装与 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1，再在仓库根目录执行以下命令。点云最远点采样和近邻分组还需 PyTorch3D。

```bash
python -m pip install -r requirements.txt -e .
```

每个任务导出一份 Zarr v2 示教。训练时用 `task_name` 选任务，数据在其他位置时用 `zarr_path` 指定路径。

| 示教导出 | 默认路径示例 | 单臂状态与动作 |
| --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim/blob/main/dexmani_sim/data_process/hdf5_to_zarr.py) | `robot_data/dexmani_sim/pour.zarr` | 19 维关节状态，19 维关节目标 |
| [DexJoCo](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/water_plant.zarr` | 23 维本体状态，22 维末端位姿与手指目标 |

## 本地训练

每次训练指定一个新的实验目录 `RUN`，续训和评测沿用该目录。

**DexManiSim · DP3**　从 Pour 任务中选取最多 100 条示教。

```bash
RUN=experiments/dp3/pour/run01
python -m dexmani_policy.train --config-name=dp3 task_name=pour \
  dataset.max_train_episodes=100 hydra.run.dir="$RUN"
```

**DexJoCo · FlowMatch**　用 `eval=dexjoco` 同时切换数据路径、本体状态、动作表示和评测环境。

```bash
RUN=experiments/flowmatch/water_plant/run01
python -m dexmani_policy.train --config-name=flowmatch eval=dexjoco \
  task_name=water_plant hydra.run.dir="$RUN"
```

- 只查看配置时，在单次训练命令末尾加 `--cfg job --resolve`。
- 中断后用 `python -m dexmani_policy.resume --run "$RUN"` 从最新断点续训。手姿 VQ-VAE 不支持续训。

## 策略配方

用 `--config-name` 选择配方。所有策略都使用本体状态。支持两个环境的配方默认使用 DexManiSim。

| 配方 | 环境 | 视觉输入 | 方法 |
| --- | --- | --- | --- |
| [`dp`](dexmani_policy/configs/dp.yaml) | 两者 | RGB 图像 | [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 用图像特征引导动作扩散 |
| [`dp3`](dexmani_policy/configs/dp3.yaml) | 两者 | XYZ 点云 | [DP3](https://github.com/YanjieZe/3D-Diffusion-Policy) 用全局点云特征引导动作扩散 |
| [`cordvip`](dexmani_policy/configs/cordvip.yaml) | DexManiSim | 手部与物体点云 | [CordViP](https://github.com/xuanxuanzzzii/cordvip) 建模手物交互与臂手协同 |
| [`maniflow`](dexmani_policy/configs/maniflow.yaml) | 两者 | XYZRGB 点云 | [ManiFlow](https://github.com/geyan21/ManiFlow_Policy) 联合训练流匹配与一致性目标 |
| [`semgeoflow`](dexmani_policy/configs/semgeoflow.yaml) | 两者 | XYZRGB 点云 | 用局部几何与颜色残差替换 ManiFlow 的逐点特征 |
| [`flowmatch`](dexmani_policy/configs/flowmatch.yaml) | 两者 | XYZRGB 点云 | 用 DiT-X 在连续动作空间做[流匹配](https://arxiv.org/abs/2210.02747) |
| [`dqrise`](dexmani_policy/configs/dqrise.yaml) | 两者 | XYZRGB 点云 | [DQ-RISE](https://github.com/rise-policy/DQ-RISE) 联合预测手臂轨迹和手姿在有序码本中的位置 |
| [`cola_flow`](dexmani_policy/configs/cola_flow.yaml) | DexJoCo | XYZRGB 点云 | [CoLA-Flow](https://arxiv.org/abs/2601.23087) 在动作片段的潜空间做流匹配 |
| [`sat`](dexmani_policy/configs/sat.yaml) | 两者 | XYZRGB 点云 | [SAT](https://github.com/XiaohanLei/SAT) 将每个动作维度的整段轨迹编码为一个 token |
| [`hantoken`](dexmani_policy/configs/hantoken.yaml) | DexJoCo | XYZRGB 点云 | [HanToken](https://aus.bot/research/hantoken/) 用腕部和手指 token 一次预测整段动作 |

`dp` 默认从头训练 ResNet-18，也可使用 [DINO 预训练权重](data/README.md)。在 DexManiSim 上，`dp`、`dp3`、`maniflow` 和 `semgeoflow` 可用 `action_key=action_ee` 切换到末端位置、6D 旋转和手指关节目标。

## 两阶段训练

DQ-RISE 和 CoLA-Flow 需要先训练动作表示，CordViP 可选用预训练编码器。用 `PRE` 表示第一阶段的输出目录。**两阶段保持任务、示教划分和策略窗口一致**，DexJoCo 还需保持随机化分组一致。

| 主策略 | 第一阶段配方 | 第二阶段加载参数 |
| --- | --- | --- |
| DQ-RISE · XHand | [`pretrain/vqvae_xhand`](dexmani_policy/configs/pretrain/vqvae_xhand.yaml) 或 [`pretrain/vqvae`](dexmani_policy/configs/pretrain/vqvae.yaml) | `initialization.codebook="$PRE/codebook.npz"` |
| DQ-RISE · Allegro | [`pretrain/vqvae_allegro`](dexmani_policy/configs/pretrain/vqvae_allegro.yaml) | `eval=dexjoco initialization.codebook="$PRE/codebook.npz"` |
| CoLA-Flow | [`pretrain/temporal_vae`](dexmani_policy/configs/pretrain/temporal_vae.yaml) | `initialization.action_vae="$PRE/checkpoints/latest.pt"` |
| CordViP | [`pretrain/cordvip`](dexmani_policy/configs/pretrain/cordvip.yaml) | `initialization.encoder="$PRE/encoder.pt"` |

**DQ-RISE · XHand**　下例选满 100 条示教时，用 90 条拟合码本、10 条选模，再用全部 100 条训练策略。

```bash
PRE=experiments/pretrain/vqvae_xhand/pour/run01
RUN=experiments/dqrise/pour/run01
shared=(task_name=pour dataset.seed=42 dataset.max_train_episodes=100)

python -m dexmani_policy.train --config-name=pretrain/vqvae_xhand "${shared[@]}" hydra.run.dir="$PRE" &&
python -m dexmani_policy.train --config-name=dqrise "${shared[@]}" \
  initialization.codebook="$PRE/codebook.npz" hydra.run.dir="$RUN"
```

**CordViP 接触监督**　先生成带接触标签的预训练数据，主策略仍读取原始示教。

```bash
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path robot_data/dexmani_sim/pour.zarr
```

## 闭环评测与回放

默认使用最新断点，优先加载 EMA 权重。评测种子 `0 1 2` 各运行 50 回合，结果写入 `$RUN/eval/<评测目录>/result_details.json`。下例每执行 8 步重新规划，需录像时加 `--video`。

以下假设模拟器仓库与本项目同级。安装命令只需执行一次。

**DexManiSim**　需要支持 CUDA 和 Vulkan 的 NVIDIA GPU。评测场景无放回抽取，不能与训练或留出场景重叠。

```bash
python -m pip install -e ../dexmani_sim
RUN=experiments/dp3/pour/run01
python -m dexmani_policy.evaluate "$RUN" --action-steps 8
```

**回放单个回合**　沿用上面的 DP3 目录，先保存初始场景和实际动作，再导出 RGB、深度和点云。

```bash
EVAL="$RUN/eval/replay01"
python -m dexmani_policy.evaluate "$RUN" --eval-seeds 0 --episodes-per-seed 1 \
  --save-replay --output-dir "$EVAL"
python -m dexmani_policy.replay_eval --eval-dir "$EVAL" --eval-seed 0 --episode-index 0
```

**DexJoCo**　在 Conda 环境 `policy` 中安装两个项目，评测和回放都通过 `run_policy.sh` 启动。

```bash
conda activate policy
python -m pip install -e '../dexjoco/dexjoco[policy]'
RUN=experiments/flowmatch/water_plant/run01
bash ../dexjoco/scripts/run_policy.sh python -m dexmani_policy.evaluate "$RUN" --action-steps 8
```

## 消融实验与结果汇总

主表实验每个任务用 100 条示教，固定 `dataset.seed=42`，用 3 个训练种子各训练 50,000 步，每批 128 个窗口。记录动作重复次数，两阶段策略固定第一阶段权重。评测时统一场景、种子、回合数和重规划间隔。

- **比较观测编码**可选 `maniflow` 和 `semgeoflow`。两者共用动作模型，后者默认只取 80 条示教，需显式对齐 `dataset.max_train_episodes`。
- **比较动作表示**可在 DexJoCo 上选 `flowmatch`、`dqrise` 和 `cola_flow`。三者共用[逐点编码器](dexmani_policy/models/obs/point_token.py)和 [DiT-X 配置](dexmani_policy/configs/common/dit_flow.yaml)。

下例比较 DP3 的两种点云编码器，共训练 6 个模型。每个模型先对评测种子取平均，再按编码器汇总跨训练种子的平均成功率和样本标准差。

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

## 策略部署

用 [`policy = load_policy(RUN)`](dexmani_policy/deployment.py) 加载策略。每回合开始时调用 `policy.reset_episode(seed=0)` 并清空观测历史。按 `policy.info.observation_fields` 提供最近 `policy.info.n_obs_steps` 帧，不足时复制首帧。

`policy.predict(history)` 从当前时刻开始预测物理动作。默认 DP3 用最近 2 帧预测 15 步，执行前 8 步后重新规划。

**真机执行前须核对动作模式、坐标系、单位、关节顺序、控制周期和相机标定。** XYZRGB 点云的颜色范围应为 `[0, 1]`。

## 扩展策略

从[配方](dexmani_policy/configs/)的 `policy._target_` 找到[策略实现](dexmani_policy/policies/)。更换观测编码器可参考 [SemGeoFlow](dexmani_policy/policies/semgeoflow.py)，更换动作表示可参考 [DQ-RISE](dexmani_policy/policies/dqrise.py) 的 `encode_actions` 和 `decode_actions`。新增配方只需覆盖与基线不同的参数。
