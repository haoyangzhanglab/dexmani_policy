# 示教数据与预训练权重

示教提供策略学习所需的观测与动作。部分配方还用外部权重或从示教预训练的产物初始化观测编码器与手姿表示。[策略配方](../README.md#策略配方)

## 任务示教

每个任务的示教保存在一个 Zarr 2 目录中。`data/` 保存按时间对齐的观测和动作，`meta/episode_ends` 标记回合边界，Zarr 属性记录任务、动作空间和控制周期。用顶层 `zarr_path` 选择示教，用 `action_key` 选择动作字段。训练按 `dataset.sensor_modalities` 读取观测。动作宽度包含配方启用的辅助目标。设为 `null` 的 `agent.action_dim` 或 `agent.state_dim` 从数据推断，显式指定的宽度须与数据一致。[策略配置](../dexmani_policy/configs)

| 数据来源 | 示教位置 | 默认动作表示与配置 |
| --- | --- | --- |
| [DexManiSim](https://github.com/haoyangzhanglab/dexmani_sim) | `robot_data/dexmani_sim/<task>.zarr` | 默认使用关节动作 `action`。 |
| [DexJoCo](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教) | `robot_data/dexjoco/<task>.zarr` | `+eval=dexjoco_env` 同时切换数据路径、机器人状态、动作和评测环境。`dp`、`dp3`、`flowmatch` 支持该配置，读取 `proprio` 和末端动作 `action_rotvec`。 |
| 真机 | 通过 `zarr_path` 指定 | 使用同一 Zarr 格式，观测和动作按所选配方读取。 |

Hand Query 读取形状为 `(5, 3)` 的 `finger_tactile_force`。DexManiSim 已对该字段做传感器归一化，策略使用 `identity` 保留输入值。

R3D 设置 `agent.use_aux_ee=true` 时，使用 `action_key=action`，并从示教的 `action_ee` 读取前 9 维作为辅助目标。部署仍输出 19 维关节动作。

## 外部权重

外部权重保存在 `data/pretrained/`，策略通过配方的 `initialization` 引用权重。激活已安装依赖的 Python 环境后，在仓库根目录运行以下命令准备默认权重。[下载入口](../scripts/utils/download_pretrained.sh)

```bash
bash scripts/utils/download_pretrained.sh
```

| 模型 | 用途与对应配方 |
| --- | --- |
| DINOv2-small | 初始化 FlowMatch、SAT 和 DQ-RISE 的 RGB 编码器。 |
| Uni3D | 初始化 R3D 的点云编码器。 |

默认下载 DINOv2-small 和 Uni3D。可用 `dinov2`（也可用 `sat` 或 `dqrise`）或 `r3d` 单独下载其中一种权重，用 `dinov3` 或 `siglip` 下载可选 RGB 权重。

## 从示教预训练

| 下游配方 | 预训练输入 | 产物与初始化配置 |
| --- | --- | --- |
| CordViP | 从手与物体点云、关节状态学习交互表征。启用接触损失时还需 `contact_map` 标签。[接触标签生成](../dexmani_policy/datasets/preprocess/contact_map.py) | `encoder.pt` → `initialization.encoder` |
| DQ-RISE | 从示教中的 XHand 关节目标学习离散手姿码本。 | `codebook.npz` → `initialization.codebook` |

在已安装依赖的 Python 环境中，从仓库根目录运行对应模块。

```bash
python -m dexmani_policy.training.pretrain.obs.cordvip
python -m dexmani_policy.training.pretrain.hand_prior.vqvae
```

CordViP 预训练用 `--resume-from RUN_DIR` 续训，移动原有示教后可同时指定 `--zarr-path NEW_PATH`。训练结束后导出 `encoder.pt`。初始化策略时，编码器及其手点云、物体点云和关节状态的归一化参数一同加载。

可从任意已保存的 CordViP 预训练 checkpoint 单独导出编码器。

```bash
python -m dexmani_policy.training.pretrain.obs.cordvip \
  --export-encoder RUN_DIR/checkpoints/latest.pt encoder.pt
```

划分由数据中的同源回合分组以及 `dataset.seed`、`dataset.val_episodes` 和 `dataset.max_train_episodes` 确定。VQ-VAE 导出的码本保存手姿、手部归一化参数及训练和验证的来源回合 ID。DQ-RISE 拟合手臂的归一化参数，并直接使用码本中的手部参数。使用其他任务的码本或码本来源超出策略划分时，从头训练会记录警告。
