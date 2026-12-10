# 示教数据与预训练权重

所有配方都需要任务示教。FlowMatch、SAT 和 DQ-RISE 默认加载 DINOv2 视觉权重。DQ-RISE 从头训练还需手姿码本，CordViP 可选用预训练观测编码器。以下命令均从仓库根目录运行。[策略配方](../README.md#策略配方)

## 任务示教

每个任务保存为一个 Zarr 2 目录。`data/` 下的观测与动作按时间步对齐，`meta/episode_ends` 记录每个回合的结束位置，根属性记录 `task_name`、`action_space` 和控制周期 `dt`。训练读取 `dataset.sensor_modalities` 中的观测和 `action_key` 指定的动作字段。点云需要有限的 XYZ 坐标，每帧至少一个点偏离原点。布尔掩码不能用作物理观测或动作。

| 数据来源 | 示教位置 | 配方与动作 |
| --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) | `robot_data/dexmani_sim/<task>.zarr` | 默认读取关节动作 `action`。 |
| [DexJoCo 示教导出](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/<task>.zarr` | `dp`、`dp3`、`flowmatch` 可加 `+eval=dexjoco_env`，同时切换数据路径、状态 `proprio`、末端动作 `action_rotvec` 和评测环境。同一行的观测采集于动作执行前，根属性为 `observation_timing=before_action`。 |
| 真机 | 用 `zarr_path` 指定 | 按同一 Zarr 结构保存配方所需的观测和动作。 |

Hand Query 需要机器人基座坐标系下的场景点云、腕部位姿 `eef_pose`、指尖位置 `fingertip_xyz` 和五指触觉力 `finger_tactile_force`。每帧触觉力形状为 `(5, 3)`，DexManiSim 已完成传感器归一化，配方使用 `identity` 保留其数值。FlowMatch、SAT 和 DQ-RISE 用 `camera_intrinsic`、`camera_extrinsic` 对齐点云和 RGB 特征，需提供与图像对应的相机标定。

## 外部视觉权重

```bash
./scripts/download_pretrained.sh
```

默认将 DINOv2-small 下载到 `data/pretrained/dinov2-small/`，供 FlowMatch、SAT 和 DQ-RISE 使用。脚本也接受 `dinov3` 和 `siglip` 参数。更换模型时需同步修改配方的 RGB 编码器和 `initialization.rgb`。DP 默认使用 ResNet。[下载脚本](../scripts/download_pretrained.sh)

## CordViP 观测编码器

使用预训练编码器时，先从手与物体点云生成接触标签，再用带标签的示教预训练。生成的数据位于原 Zarr 旁的 `cordvip/<task>.zarr`。下游策略训练读取含动作的原始示教，并加载导出的编码器和观测归一化参数。

```bash
TASK=pick_apple_messy
CORD_RUN="experiments/pretrain/cordvip/$TASK/example"
python -m pip install -e '.[preprocess]'
python -m dexmani_policy.datasets.preprocess.contact_map --zarr-path "robot_data/dexmani_sim/$TASK.zarr"
python -m dexmani_policy.training.pretrain.obs.cordvip task_name="$TASK" workspace.output_dir="$CORD_RUN"
python -m dexmani_policy.train --config-name=cordvip task_name="$TASK" initialization.encoder="$CORD_RUN/encoder.pt"
```

仅训练协调目标时，跳过标签生成，在编码器预训练命令中加 `model.contact_loss_weight=0` 和 `zarr_path="robot_data/dexmani_sim/$TASK.zarr"`。预训练中断后可用 `python -m dexmani_policy.training.pretrain.obs.cordvip --resume-from "$CORD_RUN"` 继续。若示教已搬迁，可用 `--zarr-path` 指定新位置。续训会核对划分、训练回合顺序、边界和窗口总数。策略加载编码器时会核对手与物体点云、关节状态的预处理方式。

## DQ-RISE 手姿码本

先下载上文的视觉权重，再用 VQ-VAE 从示教的 12 维 XHand 关节目标学习码本。策略沿用码本的手部归一化参数，用下游训练示教拟合 7 维手臂动作的归一化参数。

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

用完整策略 checkpoint 做 Warm Start 时，编码器或码本随策略一起加载，模型构建使用 checkpoint 中保存的配置、权重和归一化参数。外部预训练文件仅在从头训练时读取。[训练与续训](../README.md#训练)
