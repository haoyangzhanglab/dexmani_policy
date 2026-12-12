# 示教数据、外部权重与预训练实验

任务示教保存在 `robot_data/`，从外部下载的视觉权重保存在 `data/pretrained/`。本项目用示教训练得到的编码器和码本随各自的实验保存在 `experiments/pretrain/`。下表路径相对于仓库根目录。[策略配方](../README.md#策略配方)

| 产物 | 来源与位置 | 策略加载参数 |
| --- | --- | --- |
| DINOv2-small 视觉权重 | 下载到 `data/pretrained/dinov2-small/` | `initialization.rgb` |
| CordViP 观测编码器 | 编码器预训练导出到 `experiments/pretrain/cordvip/<task>/<run>/encoder.pt` | `initialization.encoder` |
| DQ-RISE 手姿码本 | VQ-VAE 训练导出到 `experiments/pretrain/vqvae/<task>/<run>/codebook.npz` | `initialization.codebook` |

## 任务示教

每个任务保存为一个 Zarr 2 目录。`data/` 下的观测与动作按时间步对齐，`meta/episode_ends` 记录每个回合的结束位置，根属性记录 `task_name`、`action_space` 和控制周期 `dt`。训练读取 `dataset.sensor_modalities` 中的观测和 `action_key` 指定的动作字段。点云需要有限的 XYZ 坐标，每帧至少一个点偏离原点。布尔掩码不能用作物理观测或动作。

| 数据来源 | 示教位置 | 配方与动作 |
| --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) | `robot_data/dexmani_sim/<task>.zarr` | 默认读取关节动作 `action`。 |
| [DexJoCo 示教导出](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/<task>.zarr` | `dp`、`dp3`、`maniflow`、`flowmatch` 和单臂 `sat`、`dqrise`、`hantoken` 用 `+eval=dexjoco_env` 切换数据路径、状态 `proprio`、末端动作 `action_rotvec` 和评测环境。同一行的观测采集于动作执行前，根属性为 `observation_timing=before_action`。 |
| 真机 | 用 `zarr_path` 指定 | 按同一 Zarr 结构保存配方所需的观测和动作。 |

DexJoCo 单臂示教的 23 维 `proprio` 依次为 XYZ、wxyz 四元数和 16 个 Allegro 实测关节角。22 维 `action_rotvec` 依次为绝对 XYZ、旋转向量和 16 个关节目标。两者的手部顺序均为食指、中指、无名指、拇指，每指四个关节。HanToken 从训练回合拟合动作均值与标准差，手部实测值和目标共用这些统计量。`action_valid` 由采样器按回合边界计算，无需写入 Zarr。

HandQuery 和 SAR-HQ 的 `point_cloud`、腕部位姿 `eef_pose` 和指尖位置 `fingertip_xyz` 在所有观测帧中均使用同一机器人基座坐标系，长度单位为米。`finger_tactile_force` 每帧形状为 `(5, 3)`，每行是对应指尖局部坐标系下的三维力。DexManiSim 已对力做传感器归一化，两个配方对这四项观测均使用 `identity`。

FlowMatch、HanToken、SAT 和 DQ-RISE 用 `camera_intrinsic`、`camera_extrinsic` 对齐点云和 RGB 特征，需提供与图像对应的相机标定。

## 外部视觉权重

```bash
./scripts/download_pretrained.sh
```

默认将 DINOv2-small 下载到 `data/pretrained/dinov2-small/`，供 FlowMatch、HanToken、SAT 和 DQ-RISE 使用。脚本也接受 `dinov3` 和 `siglip` 参数。更换模型时需同步修改配方的 RGB 编码器和 `initialization.rgb`。DP 默认使用 ResNet。[下载脚本](../scripts/download_pretrained.sh)

## 本项目的预训练实验

### CordViP 观测编码器

从手与物体点云生成接触标签，数据保存在原 Zarr 旁的 `cordvip/<task>.zarr`。已有带标签的示教可直接用于预训练。首次生成标签时执行以下命令。

```bash
TASK=pour
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path "robot_data/dexmani_sim/$TASK.zarr"
```

以 `pour` 的 100 条示教为例，两个阶段使用相同的回合顺序、划分种子和示教预算。第一阶段用接触标签和手臂、手部协调目标预训练编码器。第二阶段读取含动作的原始示教，加载第一阶段导出的编码器和观测归一化参数，再训练策略 50,000 步。[CordViP 官方训练流程](https://github.com/xuanxuanzzzii/cordvip#steps-to-train-a-policy-on-an-existing-environment)

```bash
TASK=pour
CORD_RUN="experiments/pretrain/cordvip/$TASK/example"
split=(dataset.seed=42 dataset.max_train_episodes=100)
python -m dexmani_policy.training.pretrain.obs.cordvip task_name="$TASK" "${split[@]}" workspace.output_dir="$CORD_RUN"
python -m dexmani_policy.train --config-name=cordvip task_name="$TASK" "${split[@]}" \
  initialization.encoder="$CORD_RUN/encoder.pt" training.loop.total_train_steps=50000
```

仅训练协调目标时，跳过标签生成，在编码器预训练命令中加 `model.contact_loss_weight=0` 和 `zarr_path="robot_data/dexmani_sim/$TASK.zarr"`。预训练中断后可用 `python -m dexmani_policy.training.pretrain.obs.cordvip --resume-from "$CORD_RUN"` 继续。若示教已搬迁，可用 `--zarr-path` 指定新位置。续训会核对划分、训练回合顺序、边界和窗口总数。策略加载编码器时会核对手与物体点云、关节状态的预处理方式。

### DQ-RISE 手姿码本

VQ-VAE 从每个任务的单步手指目标学习码本。策略沿用码本的手部归一化参数，用下游训练示教拟合手臂动作的归一化参数。两个阶段使用相同的示教路径和训练回合划分。续训和评测直接使用策略 checkpoint 中的码本。

DexJoCo 单臂的 [Allegro 配方](../dexmani_policy/configs/pretrain/hand_prior/vqvae_allegro.yaml) 读取 `action_rotvec[:, 6:22]`，16 个关节等权重建。默认两层各 4 个码字，组合成 16 个手姿。

```bash
TASK=water_plant
VQ_RUN="experiments/pretrain/vqvae/$TASK/example"
python -m dexmani_policy.training.pretrain.hand_prior.vqvae --config pretrain/hand_prior/vqvae_allegro \
  task_name="$TASK" workspace.output_dir="$VQ_RUN"
python -m dexmani_policy.train --config-name=dqrise +eval=dexjoco_env task_name="$TASK" \
  initialization.codebook="$VQ_RUN/codebook.npz"
```

DexManiSim 的默认配方读取 `action[:, 7:19]`，对应 XHand 的 12 个关节目标。

```bash
TASK=pick_apple_messy
VQ_RUN="experiments/pretrain/vqvae/$TASK/example"
python -m dexmani_policy.training.pretrain.hand_prior.vqvae task_name="$TASK" workspace.output_dir="$VQ_RUN"
python -m dexmani_policy.train --config-name=dqrise task_name="$TASK" initialization.codebook="$VQ_RUN/codebook.npz"
```

默认从最后一轮导出码本。在 VQ-VAE 命令中加 `--config pretrain/hand_prior/vqvae_xhand` 可使用 XHand 配方，导出验证集手姿重建平均绝对误差最低的码本。

## 少样本实验与数据划分

`dataset.seed`、`dataset.val_episodes` 和 `dataset.max_train_episodes` 控制回合划分与示教预算，`training.seed` 用于策略训练。仿真码本和预训练编码器用 Zarr 中的回合序号记录训练来源，同任务复用时须保持示教回合的顺序一致。真机规范格式按 `source_episodes` 将同源片段归为一组。

同任务实验中，若 CordViP 编码器训练、VQ-VAE 拟合或 XHand 码本选择使用了下游验证回合，策略加载产物时会报错。超出下游训练示教预算会告警。

用完整策略 checkpoint 做 Warm Start 时，编码器或码本随策略一起加载，模型构建使用 checkpoint 中保存的配置、权重和归一化参数。[训练与续训](../README.md#训练)
