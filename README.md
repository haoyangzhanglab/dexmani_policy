# DexMani Policy

从仿真或真机示教训练灵巧手操作策略，在闭环仿真中比较观测、动作表示和学习目标。

## 安装

在仓库根目录创建 `policy` 环境。

```bash
conda create -n policy python=3.10
conda activate policy
```

先安装与本机 CUDA 匹配的 PyTorch 2.4.1 和 torchvision 0.19.1。点云策略还需要匹配的 PyTorch3D。

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## 训练与评测

### dexmani_sim

安装 `dexmani_sim`，准备任务的评测种子池，将示教放在 `robot_data/dexmani_sim/<task>.zarr`。 [仿真数据准备](https://github.com/haoyangzhanglab/dexmani_sim)

```bash
RECIPE=dp3
SEED=42
RUN=experiments/train/${RECIPE}/multi_grasp/$(date +%Y-%m-%d_%H-%M-%S)_seed${SEED}
bash scripts/training/train.sh "$RECIPE" task_name=multi_grasp training.seed="$SEED" hydra.run.dir="$RUN"
```

每个主策略 Run 的产物如下。

| 路径 | 内容 |
|---|---|
| `config.yaml` | 实际生效的实验配置。`code_revision` 保存新建 Run 时的 Git commit 和工作区 dirty 状态，续训沿用 Checkpoint 中的记录 |
| `metrics.jsonl` | 按训练步数记录的指标 |
| `checkpoints/` | 策略权重及断点续训所需的训练状态 |
| `eval/<eval_id>/` | 本次评测的 `result_details.json`、逐回合 `replay/`，开启录像时另有 `videos/seed_<eval_seed>/` |

新实验使用新的 `RUN` 目录。续训时运行 `python -m dexmani_policy.training.resume --run "$RUN"`。续训需要 checkpoint 中的 `rng_state`，在下一批数据读取前恢复主进程的 Python、NumPy 和 Torch CPU 随机状态。在 CUDA 上续训还会恢复对应设备的 CUDA RNG。训练数据增强按训练 seed、epoch 和绝对样本索引确定，结果与 worker 数量和预取顺序无关。硬件差异仍可能影响训练轨迹。仅评测或用已有策略权重初始化新实验时，无需训练 RNG。

### DexJoCo

将导出的示教放在 `robot_data/dexjoco/<task>.zarr`，配方可选 `dp`、`dp3` 或 `flowmatch`。[DexJoCo 示教导出](https://github.com/haoyangzhanglab/dexjoco/blob/main/docs/dexmani_policy.md#1-在-dexjoco-导出示教)

```bash
RECIPE=flowmatch
SEED=42
bash scripts/utils/download_pretrained.sh dinov2
RUN=experiments/train/${RECIPE}/water_plant/$(date +%Y-%m-%d_%H-%M-%S)_seed${SEED}
bash scripts/training/train.sh "$RECIPE" +eval=dexjoco_env task_name=water_plant \
  training.seed="$SEED" hydra.run.dir="$RUN"
```

### 固定协议评测

在仓库根目录运行，两种仿真共用同一入口。

```bash
# 正式评测
bash scripts/eval/evaluate.sh "$RUN"

# 指定历史 checkpoint 和 raw 权重
bash scripts/eval/evaluate.sh "$RUN" \
    --checkpoint checkpoints/step_00050000.pt \
    --weights raw

# 快速调试
bash scripts/eval/evaluate.sh "$RUN" --eval-seeds 0 --episodes-per-seed 2

# DexJoCo：显式选择 rand_full 或 rand_obj
bash scripts/eval/evaluate.sh "$RUN" --randomize
bash scripts/eval/evaluate.sh "$RUN" --no-randomize
```

默认解析 `$RUN/checkpoints/latest.pt` 的符号链接。`run_dir` 和 `--output-dir` 的相对路径从命令执行目录解析，`--checkpoint` 的相对路径从 Run 目录解析，也可使用绝对路径。仿真评测默认选择 EMA，缺少 EMA 时需显式选择 `--weights raw`。部署接口 `load_policy()` 省略权重选项时沿用 checkpoint 的 `eval.use_ema`。默认设备为 `cuda:0`，推理步数和动作步数沿用 checkpoint，可用 `--device`、`--inference-steps` 和 `--action-steps` 覆盖。

正式协议依次评测 Seed 0、1、2，每组 50 个 Episode，共 150 个。主指标是三个组各自成功率的 **Mean ± Std**，Std 使用样本标准差（`ddof=1`）。终端显示百分比，JSON 保存 0～1 的成功率。单组调试时标准差为 `null`。

- **DexManiSim** 将任务的固定 Seed Pool 排序，以 shuffle seed 0 打乱，再按每组 50 个 `episode_seed` 连续切分。`eval_seed` 是组号。默认组 0、1、2 使用打乱后的前 150 个种子。不同策略和 checkpoint 共享各组内容，执行顺序与单独选组均不影响结果。`--episodes-per-seed N` 取各正式组的前 N 个（1～50）。每回合以实际的 `episode_seed` 重置环境并初始化独立 Torch Generator。结果的 `protocol.eval_pool_shuffle_seed` 和 `protocol.eval_group_size` 记录分组规则。可用 `--env-rebuild-interval` 调整组内重建间隔。训练时可用 `+env_runner.skip_intermediate_observations=true` 设置评测跳帧，评测时可用 `--skip-intermediate-observations` 或 `--no-skip-intermediate-observations` 覆盖。录像时须关闭跳帧。
- **DexJoCo** 为每个 `eval_seed` 初始化 Python、NumPy 和 Torch 的随机流，再用该 seed 创建独立环境。正式评测在同一环境连续 reset 并运行 50 个 Episode，结果用从 0 开始的 `episode_index` 标识回合。默认使用 `rand_obj`。`--no-randomize` 显式选择 `rand_obj`，`--randomize` 显式启用 `rand_full` 视觉随机化。两种模式均固定关闭动力学随机化（`randomize_dynamics=False`），与训练组和 checkpoint 保存的随机化配置无关。结果中的 `dexjoco.eval_group` 和 `dexjoco.randomize_dynamics` 记录环境实际使用的条件。

比较同一任务的不同策略时，须保持评测组、每组回合数、控制频率、`action_steps`、`inference_steps`、随机化条件及其他环境参数一致。

结果默认写入 `$RUN/eval/<eval_id>/result_details.json`，可用 `--output-dir` 指定空目录。文件逐回合更新，含实际 checkpoint、权重、评测协议和各组的完整回合记录。`completed=true` 表示所有组均已按指定数量结束。`avg_steps` 统计成功回合首次达到成功条件的平均步数，`avg_steps_all` 统计全部回合的平均执行步数。追加 `--video` 即可按 Seed 保存正式评测时的原生录像。`video` 与 `replay_artifact` 均使用相对于评测目录的路径。
DexJoCo 回合结果的可选字段 `task_info` 仅保存终止步的原生任务诊断，例如夹取次数、任务阶段、任务完成条件和任务自身的失败原因（`task_info.failure_reason`）。

### 单回合回放与导出

正式评测的结果格式为 schema 3，回放只接受 schema 2 的 Replay Artifact。每个回合的 `replay_artifact` 相对于评测目录，指向 `replay/seed_<eval_seed>/episode_<index>.npz`。用 `np.load(path, allow_pickle=False)` 读取 `actions` 和标量 JSON 字符串 `metadata`。DexManiSim 保存控制器执行的关节目标和 `scene_info`。DexJoCo 保存逐步执行的 rotvec 动作、初始布局和 reset 前三个 RandomState 的完整状态。`episode_index` 从 0 开始，DexJoCo 的 Artifact 中 `episode_seed` 为 `null`。

`simulator_revision` 记录仿真器 checkout 的完整 Git HEAD SHA。存在已暂存、未暂存或未跟踪的改动时追加 `-dirty`。非 Git 安装使用 DexManiSim 包版本或 DexJoCo 的 `SIMULATOR_REVISION`。回放在创建导出目录和仿真环境前核对该字段。复现带 `-dirty` 的评测还应保留当时的工作区改动。

```bash
# 在 policy 环境中运行。EVAL 指向包含 result_details.json 的目录。
MUJOCO_GL=egl python -m dexmani_policy.replay_eval \
    --eval-dir "$EVAL" --eval-seed 1 --episode-index 12 \
    --width 640 --height 480 --cameras all \
    --modalities rgb depth point_cloud --frame-stride 10
```

DexManiSim 的相机名为 `single_view_camera`，追加 `model_point_cloud` 可保存手和物体表面点。DexJoCo 单臂相机为 `front left right handcam_rgb`，双臂为 `back handcam_rgb_left handcam_rgb_right`。用 `--cameras` 加一个或多个名称可选择视角。

默认输出至 `$EVAL/exports/seed_<eval_seed>/episode_<index>_<width>x<height>/`，也可用 `--output-dir` 指定空目录。回放核对动作数、success、terminated、truncated 和 DexManiSim 的 failed，全部吻合后发布导出目录。复现实验时应保留模拟器代码、模型资源和运行环境。

| 文件 | 内容 |
|---|---|
| `videos/<camera>.mp4` | RGB 完整回合。帧 0 为 reset 后的画面，帧 T 为第 T 个控制动作后的画面 |
| `rgb/<camera>/<frame>.png` | 原始 RGB 关键帧。采样含帧 0、stride 的倍数以及末帧 |
| `depth/<camera>.npz` | 原始 `depth` 和布尔 `valid_mask` 的形状均为 `(关键帧数, 高, 宽)`。`near_m`、`far_m` 为米制裁剪面标量。第 i 行的 `frame_indices`、`timestamps`、`intrinsics`、`extrinsics` 对应同一深度帧 |
| `point_cloud/<camera>/<frame>.npz` | 有效像素的稠密 `points[N,6]`、`frame_index` 和 `timestamp`。XYZ 为世界坐标米，RGB 在 [0,1] |
| `model_point_cloud/{hand,object}/<frame>.npz` | DexManiSim 模型表面 XYZRGB，字段和坐标约定同相机点云 |
| `metadata.json` | 来源、帧序号、仿真时间、播放 FPS、模态、单位及逐帧标定。`calibration[相机名]` 中的 K 使用整数像素中心，[R\|t] 将世界坐标转换为 OpenCV 相机坐标 |

DexManiSim 的原始深度为 uint16 毫米，`valid_mask = depth > 0`。DexJoCo 为 float32 米，Mask 标记有限且满足 `0 < depth < far_m * (1 - 1e-5)` 的像素。筛选稠密点云时使用该 Mask，Depth 文件保留原始像素值。

Artifact 的 `metadata.steps` 等于结果行的 `total_steps`，均为实际动作数。结果行的 `steps` 记录首次满足成功条件时的动作步。因策略观测无效而中止的回合保留已执行的动作和 `failure_reason`。若尚未执行动作，回放只导出 reset 帧。

MP4 使用 ImageIO 的 PyAV 后端编码为 H.264。仿真时间为 `frame_index × dt` 秒。默认视频沿用环境播放帧率，缺省时取控制频率。`--fps` 仅调整播放速度。

## 策略配置

| 配方 | 方法 | 来源 |
|---|---|---|
| [dp](dexmani_policy/configs/dp.yaml) | RGB 扩散策略 | [论文](https://arxiv.org/abs/2303.04137) · [代码](https://github.com/real-stanford/diffusion_policy) |
| [dp3](dexmani_policy/configs/dp3.yaml) | XYZ 点云与关节状态扩散策略 | [论文](https://arxiv.org/abs/2403.03954) · [代码](https://github.com/YanjieZe/3D-Diffusion-Policy) |
| [flowmatch](dexmani_policy/configs/flowmatch.yaml) | 关节空间流匹配，可选 DeCAL 式手臂与手部动作分解 | [DeCAL 论文](https://arxiv.org/abs/2609.09119) · [代码](https://github.com/AureleoPKU/DeCAL) |
| [r3d](dexmani_policy/configs/r3d.yaml) | 预训练三维表征 | [论文](https://arxiv.org/abs/2604.15281) · [代码](https://github.com/Wushr-Lance/R3D-Policy) |
| [maniflow](dexmani_policy/configs/maniflow.yaml) | 流匹配与一致性训练 | [论文](https://arxiv.org/abs/2509.01819) · [代码](https://github.com/allenai/maniflow) |
| [sat](dexmani_policy/configs/sat.yaml) | RGB‑3D 观测与 SAT 动作预测，默认 8 层 × 384 维 | [论文](https://arxiv.org/abs/2603.03960) · [代码](https://github.com/XiaohanLei/SAT/tree/cd7c0a8877d6090a9a85ebee0ceca961830b3654) |
| [dqrise](dexmani_policy/configs/dqrise.yaml) | 联合预测手臂动作与离散手型 | [论文](https://arxiv.org/abs/2509.17450) · [代码](https://github.com/rise-policy/DQ-RISE) |
| [dexlatent](dexmani_policy/configs/dexlatent.yaml) | XHand 连续手姿先验 | [论文](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Cross-Hand_Latent_Representation_for_Vision-Language-Action_Models_CVPR_2026_paper.html) · [代码](https://github.com/EmptyBlueBox/DexLatent) |
| [afro](dexmani_policy/configs/afro.yaml) | 场景动力学预训练 | [论文](https://arxiv.org/abs/2512.00074) · [代码](https://github.com/KolaKivy/AFRO) |
| [cordvip](dexmani_policy/configs/cordvip.yaml) | 手物接触与协调表征 | [论文](https://arxiv.org/abs/2502.08449) · [代码](https://github.com/xuanxuanzzzii/cordvip) |
| [adaptac](dexmani_policy/configs/adaptac.yaml) | 未来接触力引导动作 | [论文](https://arxiv.org/abs/2505.13982) · [代码](https://github.com/kingchou007/adaptac-dex) |
| [hand_query](dexmani_policy/configs/hand_query.yaml) | 用腕部与指尖位置、触觉力查询场景点云 | 本仓库 |
| [hand_query_foresight](dexmani_policy/configs/hand_query_foresight.yaml) | 训练时用专家动作预测未来 Hand Query，与 EMA 编码器对齐 | 本仓库 |

Hand Query 使用四路观测。`point_cloud`、`eef_pose` 和 `fingertip_xyz` 采用机器人基座坐标系，位置单位为米。`finger_tactile_force` 使用各指传感器的局部坐标系。指尖与触觉数据均从拇指排到小指。

序列窗口按 episode 计数。用 `dataset.sampler.window_info(indices)` 可查询未裁剪的窗口起点，以及所属 episode 的起始行和结束行（不含）。读取时，左、右 padding 分别重复该 episode 的首帧和末帧。`dataloader.shuffle=true` 时，每个 epoch 在内存中保留一份随机排列，续训从该排列的相应位置继续。

Fresh 训练在拟合 Normalizer 时按 Zarr chunk 验证所选训练 episode 的观测与动作。identity 和继承 affine 的字段也参与验证。Warm-start 和 Resume 在载入权重前逐字段验证一次。观测编码器预训练在 Dataset 构造时验证 val，在训练初始化时验证 train；CordViP 启用 contact loss 时同时检查接触标签。遇到 NaN/Inf 时，`InvalidObservationError` 会给出字段、Zarr 路径、episode、读取行范围和首个异常位置。uint8 RGB 只检查形状和类型。

`hand_query_foresight` 只保留当前动作和未来目标帧都在同一 episode 内的窗口。追加 `agent.foresight_enabled=false` 可在相同窗口上训练纯 Flow Matching 基线。

`optimizer.obs_lr=0` 将整个观测编码器冻结在 eval 模式。未单独指定时继承 `optimizer.lr`。使用 `cosine_with_min_lr` 时，`training.lr_min_ratio` 指定各参数组相对自身初始 LR 的最低比例，取值范围为 `[0, 1)`。Dataset 增强由各配方独立控制。

策略 EMA 每次 optimizer update 后更新一次。checkpoint 的 `global_step` 是已完成的更新数，也是下一次 EMA 使用的零基索引。`update_after_step=0` 时前两次更新直接复制参数。

三个点云字段 `point_cloud`、`hand_pointcloud` 和 `object_pointcloud` 每帧均为固定点数的稠密 `[N,C]`。XYZ 使用各数据源的既定坐标系，单位为米。所有点均来自有效深度测量或模型表面采样。点数不足时由生产端重复有效点，hand/object 模板保留点的行序与对应关系。允许真实原点，禁止用零点填充。不符合约定的数据需从正确的生产端重新生成。空点云、整帧 XYZ 全零或模型使用的通道含非有限值均属于无效观测。在线评测在 episode 的 `failure_reason` 中记录无效观测。

使用 RGB 标定时，`camera_intrinsic` 始终对应当前 RGB 的像素坐标，按行展平为 9 个数。Dataset 和部署端在 resize 和 crop 时同步更新内参，训练使用随机裁剪，部署使用中心裁剪，同一窗口内的各帧共用偏移。模型投影时再应用 backbone 的 resize 变换。

RGB 的 resize 和 crop 均在 uint8 上执行。`dataset.rgb_color_aug` 指定的颜色增强函数接收和返回形状为 `[T,C,H,W]` 的 uint8 窗口。内置增强仅在训练时按概率选中窗口后转换为 float32。

部署接口返回从窗口第 `n_obs_steps - 1` 行（零基）开始的 FP32 物理动作。启用 `center_rotvec` 时，每臂的旋转在拟合归一化前左乘 `Rx(π)`，部署解码时恢复到环境坐标系。R3D 启用 `use_aux_ee` 时训练目标为 19 维关节动作加 9 维辅助末端姿态，环境只接收 19 维关节动作。

DQ-RISE 训练从 VQ-VAE 导出的手姿码本初始化。`zero_hit_ratio` 表示本轮未命中的 code 占本层码本的比例。两种导出配方和指标定义见[预训练说明](data/README.md)。

## 文档

- [预训练权重](data/README.md)
- [SSH 远程训练](SSH服务器训练部署.md)
