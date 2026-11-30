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

每个运行目录同时只允许一个训练或续训进程。撞到正在使用的目录时，命令会立即退出。预训练也遵循同一约定。

新训练可传入 `+max_updates=N`，续训可传入 `--max-updates N`，限制本次运行的更新步数。达到步数上限时会保存 checkpoint，后续可沿原训练预算继续。

### DexJoCo

将导出的示教放在 `robot_data/dexjoco/<task>.zarr`。在 `dexmani_policy/configs/` 下新建配方，`defaults` 依次引用 `dp` 或 `dp3`、`eval/dexjoco` 和 `_self_`。训练时将配方名和 `task_name=<task>` 传给 `train.sh`。评测使用与数据导出相同的 DexJoCo 提交，并设置 `MUJOCO_GL=egl`。 [DexJoCo 示教导出与评测](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md)

## 策略配置

| 配方名 | 方法 |
| --- | --- |
| `dp` / `dp3` | 分别基于 RGB 和点云的扩散策略 |
| `r3d` | 用预训练三维表征生成动作 |
| `maniflow` | 结合 Flow Matching 与一致性学习 |
| `interaction_flow` | InteractionFlow：结构化手物交互驱动 Rectified Flow，使用标准 Flow Matching Loss 训练。 [InteractionFlow 模型架构](docs/InteractionFlow模型架构.md) |
| `flowmatch` | 原始19维关节空间的 Flow Matching，默认关闭 Factorized 模式；与 SAT、DQ-RISE、DexLatent 共享观测编码。 [动作表示](docs/手部动作表示.md#flowmatch) |
| `sat` | 用 RGB、点云和关节状态观测生成关节轨迹 |
| `dqrise` / `dexlatent` | 用 RGB、点云和关节状态观测生成手姿码本索引或连续手部潜变量 |
| `afro` / `cordvip` | 分别从场景变化和手物交互学习观测表征 |
| `adaptac` | 用未来接触力引导动作生成 |

训练参数 `agent.action_repeat` 指定每个已编码观测和动作目标采样几组独立的噪声与时间步。FlowMatch、InteractionFlow、SAT、DQ-RISE、DexLatent 默认取 4，其余策略默认取 1。例如，给 DP3 训练命令追加 `agent.action_repeat=4`，原始 batch 为 128 时，观测编码器处理 128 个窗口，动作 Decoder 计算 512 组目标并对损失取均值。每次 optimizer 更新使用的示教窗口数仍由 batch size 和梯度累积决定。

InteractionFlow 的观测字段与动作窗口见[方法说明](docs/InteractionFlow模型架构.md)，训练、续训和评测命令见[运行](docs/InteractionFlow模型架构.md#运行)。EMA 默认开启，用于权重平均与评测，也可通过 `training.use_ema=false` 关闭。

## 修改实验

模块职责、训练与推理调用关系，以及新增策略和观测字段的入口见[项目架构](docs/项目架构.md)。各方法配方独立展开，方法间的参数差异直接在各自 YAML 中维护。

## 文档

- 了解项目和数据　[项目架构](docs/项目架构.md) · [示教数据格式](docs/仿真数据集格式.md)
- 理解策略　[InteractionFlow 模型架构](docs/InteractionFlow模型架构.md) · [触觉与交互建模](docs/触觉与交互建模.md) · [手部动作表示](docs/手部动作表示.md)
- 查看 `pour` 的训练曲线、checkpoint 与 EMA 对照、独立场景结果及失败分析　[InteractionFlow 实验报告](docs/InteractionFlow实验报告.md)
- 运行实验　[预训练权重](data/README.md) · [观测预训练](docs/观测预训练.md) · [仿真评测与选模](docs/仿真评测机制.md) · [SSH 远程训练](docs/SSH服务器训练部署.md)
