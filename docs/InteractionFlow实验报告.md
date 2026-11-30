# InteractionFlow 在灵巧倒水任务上的实验报告

2026 年 11 月 30 日。任务为 `dexmani_sim/pour`，三种神经策略共用 100 条示教、训练 seed 42、6 层 DiTX，各训练 50,000 次参数更新。

## 结论

在开发集的 100 个场景上，50k EMA 权重的成功率分别为 **完整版 54%、Scene + State 66%、Interaction + State 49%**。在预先留出的另一批 100 个场景上，完整版成功 **60 次**，Scene + State 成功 **56 次**。同一场景配对后，完整版独赢 21 场、独失 17 场，双侧精确 McNemar 检验 p = 0.627。交互分支的平均收益仍未确立，开发集上 12 个百分点的劣势也没有在确认集复现。Interaction + State 只在开发集评过。[开发集逐 checkpoint 结果](../experiments/train/interaction_flow/pour/seed42_100demo_50k/checkpoint_eval/report.md) · [确认集逐回合记录](../experiments/pour_interaction_study/confirmation)

**最值得解决的是抬杯后如何对准碗。** 确认集上，完整版有 94 场把杯子抬高至少 5 cm，其中 22 场未把球倒进碗。Scene + State 有 97 场抬杯，其中 31 场在这一阶段失败。历史示教迁移对照在同一确认集得到 99/100，提供了腕部应如何随场景布局变化的线索。其动作来自检索、轨迹平移与 IK，成绩单列在历史对照中。对神经策略而言，仍需直接验证模型能否从观测学出这一关系，以及逐指反馈能否额外挽救失败回合。[分阶段统计与配对结果](../experiments/pour_interaction_study/results.json)

## 1. 任务、数据与评测口径

`pour` 要求灵巧手拿起杯子，把杯内的一颗刚体球倒入碗中，将杯子放回杯垫并松手。仿真用球代理被倒出的内容物。成功需同时满足球相对碗的水平距离 < 8 cm、竖直距离 < 4 cm，杯与杯垫包围盒中心的水平距离 < 6 cm、杯底与垫顶的高度差绝对值 < 3 cm，以及手曾闭合后发出释放命令。全部条件需连续保持 5 个控制步。每回合最多 400 步。后文的“抬杯”是诊断指标，整任务评分采用上述官方条件。[倒水任务定义](../../dexmani_sim/dexmani_sim/envs/pour.py) · [成功保持与释放判定](../../dexmani_sim/dexmani_sim/envs/base_env.py)

| 项目 | 实际设置 |
|---|---|
| 训练数据 | 从 150 条仿真示教中按 seed 42 取相同的 100 条，共 28,238 帧、27,538 个训练窗口。训练配置的验证轨迹数为 0 |
| 场景变化 | 固定物体型号与初始偏航，随机桌高和各物体的水平位置。初始 Y 区间分别为杯 [−0.30, −0.05] m、杯垫 [−0.02, 0.08] m、碗 [0.16, 0.36] m |
| 开发集 A | 官方 200 个倒水评测 seed 排序后用 `random.Random(42)` 打乱，前 100 个场景用于 checkpoint、权重和开发对比 |
| 确认集 B | 同一排列的后 100 个场景。A、B 互不重叠，两者也与选中示教的来源 seed 无交集。查看 B 的结果前，历史研究已指定用示教迁移与 50k Scene + State 作主要比较 |
| 闭环执行 | 每次读最近 2 帧，10 步 Euler 积分，返回 15 个未来关节目标，执行前 8 步后重读观测。控制周期约 62.5 ms，两次规划相隔约 0.5 s |
| 物理场景 | 默认每回合按该场景 seed 重置，每 25 回合新建一次 PhysX 实例。B 上还用同样顺序逐回合新建实例，以检查物理场景复用的影响 |

配置中的 `dataset.seed=42` 决定示教抽取，`training.seed=42` 固定训练随机性。评测时的 `--seed 42` 决定官方场景池的抽取顺序。每个回合有自己的场景 seed，原生 runner 用它初始化场景和策略采样器。更换评测场景可以观察同一份权重的泛化。表中的 Wilson 95% 区间描述固定权重下有限场景样本带来的不确定性。三组各只有一个训练 seed，无法用这些区间估计重新训练的波动。[训练配置及示教索引](../experiments/train/interaction_flow/pour/seed42_100demo_50k/full_b128_eager/config.yaml) · [种子划分](../dexmani_policy/evaluation/seeds.py) · [确认集原始协议](../experiments/pour_interaction_study/confirmation_protocol.txt)

## 2. 三种神经策略究竟比较了什么

三组均用条件 Rectified Flow 学习 7 个机械臂关节和 12 个手指关节的目标。每帧从 1,024 个 XYZ 点形成 128 个局部 patch，每个 patch 取 32 个近邻，在中心位置采样冻结的 DINOv2-small 图像特征。State 编码 19 维关节状态。Interaction 以腕部和五指为查询，融合手部运动学、逐指三维力和场景特征。实验中的 Scene 指视觉场景 token，没有文本输入。ManiFlow 后续调整的 256 点默认值只适用于 ManiFlow。[神经策略入口](../dexmani_policy/agents/policies/interaction_flow.py) · [模型架构](InteractionFlow模型架构.md) · [ManiFlow 配置](../dexmani_policy/configs/maniflow.yaml)

| 策略 / `condition_mode` | 两帧观测供动作解码器读取的内容 | 每层条件注意力 | 可训练参数 |
|---|---|---|---:|
| 完整版 / `full` | 256 个 Scene + 2 个 State，另一路 12 个 Interaction | 先读场景与状态，再读交互 | 116.23 M |
| Scene + State / `scene_state` | 256 个 Scene + 2 个 State | 一次交叉注意力 | 90.75 M |
| Interaction + State / `interaction_state` | 2 个 State + 12 个 Interaction | 一次交叉注意力 | 91.29 M |

Interaction + State 仍用点云和 RGB 构造交互 token。它移除的是解码器直接读取场景 patch 的通路。完整版与两种消融同时改变了可见信息、交叉注意力结构和参数量，因此这组三方比较只能估计整个配置的效果。[条件打包](../dexmani_policy/agents/policies/interaction_flow.py) · [三种解码路径](../dexmani_policy/agents/action_decoders/backbones/interaction_ditx.py)

三组均使用 6 层 DiTX、隐藏宽度 768、8 个注意力头、16 步动作窗口。每个观测窗口采样 4 组噪声与 flow 时间，以速度预测的均方误差（MSE）训练。正式运行使用 FP32 eager、batch 128、梯度累积 1、AdamW、梯度范数上限 1.0。学习率用 5,000 步预热至 1×10⁻⁴，再按余弦衰减至 5×10⁻⁷。每个 10k checkpoint 同时保存模型权重和 EMA 权重。[正式运行配置](../experiments/train/interaction_flow/pour/seed42_100demo_50k/full_b128_eager/config.yaml) · [损失与动作窗口](InteractionFlow模型架构.md#动作窗口与训练目标)

## 3. 训练是否收敛

| 策略 | 第 1 步 loss | 10k | 20k | 30k | 40k | 50k | 实际训练耗时 |
|---|---:|---:|---:|---:|---:|---:|---|
| 完整版 | 1.4483 | 0.004254 | 0.001567 | 0.000963 | 0.000429 | 0.000329 | 8 时 07 分 32 秒 |
| Scene + State | 1.4483 | 0.004439 | 0.001779 | 0.001004 | 0.000487 | 0.000453 | 7 时 32 分 52 秒 |
| Interaction + State | 1.4483 | 0.004893 | 0.001840 | 0.001106 | 0.000463 | 0.000405 | 4 时 14 分 07 秒 |

三条训练曲线总体持续下降。三次正式训练各有 501 条日志，所记录的 loss 和梯度范数均为有限值，训练循环也在每次更新前检查有限性。表中是对应更新的日志值。三次训练循环合计 **19 时 54 分 31 秒**，单独评测耗时另计。完整版最后的训练误差最低，开发集闭环成功率最高的是 Scene + State。模拟执行、接触和多步误差积累共同决定任务成败，训练 MSE 只能衡量示教窗口上的预测误差。[完整版日志](../experiments/train/interaction_flow/pour/seed42_100demo_50k/full_b128_eager/metrics.jsonl) · [Scene + State 日志](../experiments/train/interaction_flow/pour/seed42_100demo_50k/scene_state_b128_eager/metrics.jsonl) · [Interaction + State 日志](../experiments/train/interaction_flow/pour/seed42_100demo_50k/interaction_state_b128_eager/metrics.jsonl)

![左图为三种策略的训练误差，右图为五个 EMA checkpoint 在开发集的闭环成功率](figures/interaction_flow_pour.png)

图中训练误差按最近 10 个日志点取中位数，纵轴为对数刻度。闭环曲线的每个点对应同一批 100 个场景上的完整 rollout。

早期另有两次未进入结果表的启动。编译模式下，batch 128 出现 CUDA OOM，报错时还需分配 386 MiB。batch 64 在第 0 步触发 `Non-finite loss or gradient norm`。该检查合并了前向 loss 和梯度范数两个条件，日志没有定位首个非有限张量，因而没有根据把异常归结到某个交互层或触觉输入。[显存错误日志](../experiments/train/interaction_flow/pour/seed42_100demo_50k/full_b128/train.log) · [非有限值日志](../experiments/train/interaction_flow/pour/seed42_100demo_50k/full_b64/train.log) · [梯度检查实现](../dexmani_policy/training/optimization.py)

## 4. 闭环评测

### 4.1 开发集 A 的五个 EMA checkpoint

| 策略 | 10k | 20k | 30k | 40k | 50k | 50k 成功率的 Wilson 95% 区间 |
|---|---:|---:|---:|---:|---:|---|
| 完整版 | 34% | 49% | 51% | 53% | 54% | 44.3%–63.4% |
| Scene + State | 34% | 51% | 54% | 60% | **66%** | 56.3%–74.5% |
| Interaction + State | 31% | 36% | 38% | 42% | 49% | 39.4%–58.7% |

每格 100 回合。三者在已测步数中各自的最高值都出现在 50k。完整版从 20k 到 50k 增加 5 个百分点，Scene + State 增加 15 个百分点，Interaction + State 增加 13 个百分点。50k 时，完整版和 Scene + State 分别独赢 15、27 个场景，配对 p = 0.088。Scene + State 相对 Interaction + State 独赢 28 场、独失 11 场，配对 p = 0.0095。这里的两两比较属于开发集探索，反复查看这些场景后选出的配置需要独立确认。[每组 100 回合的原始路径、区间和配对 seed](../experiments/train/interaction_flow/pour/seed42_100demo_50k/checkpoint_eval/summary.json)

### 4.2 同一 checkpoint 的原始权重与 EMA 权重

EMA 对训练过程中连续更新的参数做指数移动平均。Raw 直接取该训练步的参数。每一行固定模型、训练步数、场景顺序与推理预算，只切换权重。差值为 Raw 减 EMA，独赢场次按场景 seed 配对。

| 策略 | 步数 | EMA | Raw | 差值（百分点） | 仅 Raw 成功 | 仅 EMA 成功 | 配对 p | Holm 校正 p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 完整版 | 40k | 53% | 48% | −5 | 13 | 18 | 0.473 | 1.000 |
| 完整版 | 50k | 54% | 56% | +2 | 9 | 7 | 0.804 | 1.000 |
| Scene + State | 40k | 60% | 56% | −4 | 11 | 15 | 0.557 | 1.000 |
| Scene + State | 50k | 66% | 58% | −8 | 6 | 14 | 0.115 | 0.577 |
| Interaction + State | 40k | 42% | 53% | +11 | 18 | 7 | 0.043 | 0.260 |
| Interaction + State | 50k | 49% | 49% | 0 | 5 | 5 | 1.000 | 1.000 |

六组中 EMA 较高三组、Raw 较高两组、一组持平。最大变化是 Interaction + State 40k 使用 Raw 多成功 11 场，同时校正六次比较后 p = 0.260。50k 时，即使 Interaction + State 总成功率完全相同，仍有 10 个场景交换了成败。当前数据支持后续比较预先固定权重口径。B 上已有结果使用 EMA，尚无 B 上的 Raw 对照。[六组逐场配对、Wilson 区间与 Holm 结果](../experiments/train/interaction_flow/pour/seed42_100demo_50k/raw_vs_ema/summary.json)

### 4.3 确认集 B 与物理实例复用

| 50k EMA | A，每 25 回合重建 | B，每 25 回合重建 | B，每回合重建 |
|---|---:|---:|---:|
| 完整版 | 54/100 | **60/100** | **59/100** |
| Scene + State | **66/100** | 56/100 | 57/100 |
| Interaction + State | 49/100 | 未评测 | 未评测 |

B 的默认协议下，完整版与 Scene + State 的 Wilson 95% 区间分别为 50.2%–69.1%、46.2%–65.3%。完整版减 Scene + State 的配对差为 +4 个百分点，按场景成对自助抽样的 95% 区间为 **−8 至 +16**。逐回合重建后差为 +2 个百分点，区间为 **−11 至 +15**，独赢 23、独失 21，p = 0.880。两个协议复用同一批 B 场景，不能合并当作 200 个独立样本。[确认集明细](../experiments/pour_interaction_study/confirmation) · [逐回合重建明细](../experiments/pour_interaction_study/fresh) · [配对区间](../experiments/pour_interaction_study/results.json)

重建协议对某些单回合的影响大于对总成功率的影响。完整版有 25 个 B 场景改变成败，Scene + State 有 27 个。历史评测中，复用的 PhysX 实例曾在 seed 20425 拒绝初始化。原生评测器遇到此类重置异常，会新建实例并用原 seed 重试一次。中断续跑时重叠的 17 场逐项复现了成败和阶段步数，原定种子全部保留。[重置与续跑核验](../experiments/pour_interaction_study/continuations/full_from_block_75/recovery.json) · [仿真评测机制](仿真评测机制.md)

## 5. 哪一步失败，交互分支又解释了多少

下表是同一批 B 场景中依次达到各阶段的回合数。抬杯要求杯子相对初始高度抬高至少 5 cm。“球入碗且杯归位”要求两种放置条件同时成立。最后一列来自官方终局成功条件。

| 50k EMA，确认集 100 场 | 抬杯 | 抬杯后球入碗 | 球入碗且杯归位 | 释放并保持成功 |
|---|---:|---:|---:|---:|
| 完整版 | 94 | 72 | 64 | 60 |
| Scene + State | 97 | 66 | 58 | 56 |

按最先没有达成的阶段拆解，完整版 40 场失败依次为 **6、22、8、4**，Scene + State 的 44 场失败依次为 **3、31、8、2**。另一项诊断重跑了 A 的前 50 场，两组相应为 **4、9、4、3** 和 **1、15、4、1**。两批数据都把主要损失定位在抬杯到球进入碗的转换。仅凭阶段记录还无法区分腕部对位、倾角与抓持滑移各占多少。[完整版 B 阶段日志](../experiments/pour_interaction_study/confirmation/full/stages.jsonl) · [Scene + State B 阶段日志](../experiments/pour_interaction_study/confirmation/scene_state/stages.jsonl) · [开发集阶段统计](../experiments/pour_interaction_study/results.json)

**当前实现提供了交互信息的路径，现有实验仍缺少对该信息用途的直接测量。** 六个手部 token 可以用相对几何查询所有场景 patch。训练目标只要求还原动作速度，没有独立监督指明当前应跟随杯、碗还是杯垫。解码器每层两路交叉注意力的残差门由 flow 时间调制。这个时间表示一次动作生成中的噪声进度。真实操作阶段仍要从观测推断。编码器自身另有依赖实测触觉与手状态的门，两种门的输入和作用不同。[手物编码器](../dexmani_policy/agents/obs_encoder/interaction/hand_object_interaction.py) · [逐指触觉融合](../dexmani_policy/agents/obs_encoder/interaction/tactile.py) · [动作解码器](../dexmani_policy/agents/action_decoders/backbones/interaction_ditx.py)

举例来说，同样的握杯手形可能出现在向碗移动和倒完返回杯垫两个阶段，此时需要跟随的目标、腕部方向都不同。用 6 个手部查询压缩全场景，可能丢失远处目标的细节，这是对 Interaction + State 表现的一种解释。完整版保有直接场景通路，加入第二路后还多出约 2,548 万个可训练参数。现有数据无法把结果归因于信息压缩、串联注意力、数据量或触觉中的某一项，也没有证据把差异定性为实现错误。最直接的判据是，在同一动作接口与同等网络容量下，破坏逐指对应关系是否会稳定降低抓持阶段成功率。

## 6. 历史探索及其解释范围

历史的示教迁移对照从首帧 XYZRGB 点云拟合场景参考点，训练时对齐示教并做逐阶段回归，推理时检索一条训练示教、修正腕部平移，沿用其腕部朝向、手指命令和节奏。其 21 维末端与手指动作经 IK 和关节 PD 执行。InteractionFlow 由神经网络生成 19 维关节目标。因此，迁移方案的 99/100 与 Scene + State 的 56/100 衡量两套完整系统的差异。下面只把这些试验用于定位任务瓶颈。[历史设计与完整消融](InteractionFlow研究记录.md) · [原始结果汇总](../experiments/pour_interaction_study/results.json)

| 问题 | 已完成的对照与成功次数 | 能支持的判断 |
|---|---|---|
| 低成本关节预测是否足够 | A，每组 100 场。10k 残差行为克隆依次给物体几何、加手物相对位置、再加逐指载荷，得到 0、1、4。整段关节轨迹拟合的时钟、接触对齐、指定握姿、在线相位修正分别为 3、3、3、4 | 单独加入几何或触觉特征，在这些小模型和训练预算上仍很难产生可执行的整段动作 |
| 在相同 IK 下，腕部几何修正有多大作用 | 直接重放与修正腕部在 A 为 24/100、100/100，在 B 为 27/100、99/100。B 中修正独赢 72 场、独失 0 场，差值 95% 区间 +63 至 +81 个百分点。逐回合新建 B 为 24/100、99/100 | 固定检索示教、腕部朝向、手指命令和动作接口后，腕部平移修正解释了大幅增益 |
| 标称倒水是否依赖精细握姿或触觉 | B 上，相位平均手指轨迹为 99/100，仅用运动学对齐、全程无触觉为 100/100。A 上故意换握姿为 94/100，线性时钟为 97/100。用训练掩码监督参考点时，直接重放、迁移和平均手形分别为 29/100、100/100、100/100 | 错配握姿能损害部分回合。固定物型和标称动力学下，典型握姿已能完成绝大多数回合 |
| 抓前目标突然移动时需要什么观测 | A 前 40 场，第 16 步将杯与球同时沿 X 平移 ±5 cm。Scene + State 为 24/40，首帧计划为 9/40，持续视觉更新为 31/40，加触觉触发为 33/40。后两者独赢 3、独失 1，p = 0.625 | 目标移动后更新视觉带来明显收益，触觉触发的额外收益尚不确定 |
| 手指变软后，实测载荷是否有独立价值 | 第 100 步将 12 个手指关节的 PD 刚度降至 25%。A 前 40 场上，原命令、按示教形变固定增益抓紧、按实测载荷反馈为 30、36、38。B 逐回合新建时，载荷反馈 97/100，固定增益 98/100，仅固定增益成功 1 场，p = 1 | 开发集上的 2 场反馈增益没有在确认集复现。固定增益仍随示教阶段和手指改变抓紧量 |
| 更换任务后的迁移能力 | `pick_apple_messy` 单独用该任务 100 条示教重新拟合，留出 50 场。直接重放 12/50，腕部迁移 30/50，平均手形 32/50。迁移与重放独赢 22、独失 4，p = 0.00053 | 腕部几何修正的收益延伸到这一任务。该数字来自重新拟合的历史方法，神经策略在此任务没有对应实验 |

另外 50 条未参与拟合的示教被用于离线几何探针。固定源示教，只平移一种物体的可见点 1 cm，抓杯时腕部随杯移动 1.03 cm，倾倒时随碗移动 0.99 cm，释放时随杯垫移动 0.96 cm，均为中位数。这是对已有计划的输入敏感性测量，独立于物理闭环成功率。它给神经策略留下了一个可检验的预测，即同一模型对同一目标位移的响应应随操作阶段改变。[三物体、三阶段的完整响应](../experiments/pour_interaction_study/landmark_probe.json)

由于布局中各物体沿 Y 轴占据不同区域，物型与偏航也固定，算法可以利用位置和颜色的规律。对真实灵巧控制更有区分力的问题是，在几何相同而质量或摩擦变化时，学习到的策略能否在限制指尖最大载荷的同时避免滑脱。现有仿真结果还不足以声称获得可泛化的逐指接触表征或真机增益。[布局与压力测试记录](InteractionFlow研究记录.md)

## 7. 后续基于学习的实验顺序

| 优先级 | 建议实验 | 保持可比的条件与判定指标 |
|---|---|---|
| 1 | 用 Scene + State 的同一 DiTX 配方，分别学习 19 维关节动作和 21 维末端加手指动作 | 示教、场景、推理与训练预算固定。单列动作接口与 IK 的影响，并检查“已抬杯 → 球入碗”的条件成功率 |
| 2 | 在选定的同一动作接口上，让网络根据观测学习任务相关的腕部参考点或相对位姿，再学习腕部动作与 12 个手指目标 | 与等参数的全局场景网络比较。在固定其他物体时平移杯、碗或杯垫，测量各阶段腕部响应，并用真实闭环确认几何响应能否挽救失败 |
| 3 | 在腕部目标相同的条件下训练逐指修正分支，分别输入真实逐指力、总载荷和去除逐指对应的信息 | 对齐参数量和训练步数，区分重新训练的消融与推理时遮蔽。评测低摩擦、不同质量和载荷上限，分别报告滑脱、过力和整任务成功 |

这三项是待验证的实验设计。下一轮应在开发场景上冻结模型、训练步数和权重选择，在新的留出场景与至少三组训练 seed 上比较。报告每个训练 seed 的逐场配对差，同时给出跨训练 seed 的波动。这样才能判断成功率提升来自学到的手物关系、动作表示，还是某次训练或某一批布局。

## 8. 复现神经实验与核查原始数据

从本仓库根目录运行。下例复现完整版，`mode` 也可设为 `scene_state` 或 `interaction_state`。训练使用独立输出目录。

```bash
mode=full
bash scripts/training/train.sh interaction_flow task_name=pour \
  "agent.condition_mode=$mode" agent.n_layers=6 agent.num_points=1024 \
  dataset.max_train_episodes=100 dataset.seed=42 training.seed=42 \
  training.loop.total_train_steps=50000 training.use_compile=false \
  dataloader.batch_size=128 training.loop.gradient_accumulation_steps=1 \
  "hydra.run.dir=experiments/reproduce/pour_$mode"
```

下面用现有 checkpoint 复评开发集 A。更换 `mode`、`step`、`weights` 即可复评其他组合。评测入口默认创建新的输出目录。

```bash
mode=scene_state
step=00050000
weights=ema
root=experiments/train/interaction_flow/pour/seed42_100demo_50k
ckpt="$root/${mode}_b128_eager/checkpoints/step_$step.pt"
bash scripts/eval/evaluate.sh --checkpoint "$ckpt" --weights "$weights" \
  --seed 42 --episodes 100 --inference-steps 10 --action-steps 8 \
  --env-rebuild-interval 25
```

要精确复评 B，可在同一 shell 中从已归档的记录读取有序 seed 列表，并显式传入。将末行的 25 改成 1 即可复现逐回合重建协议。

```bash
mapfile -t confirmation_seeds < <(python3 - <<'PY'
import json
from pathlib import Path

path = Path("experiments/pour_interaction_study/confirmation/scene_state/result_details.json")
print(*json.loads(path.read_text())["seeds"], sep="\n")
PY
)
bash scripts/eval/evaluate.sh --checkpoint "$ckpt" --weights ema \
  --seed 42 --seeds "${confirmation_seeds[@]}" \
  --inference-steps 10 --action-steps 8 --env-rebuild-interval 25
```

**数据核算。** A 上 15 组 EMA 共 1,500 回合，6 组 Raw 共 600 回合。阶段诊断、确认集、重建、历史对照、扰动和苹果实验另有 3,410 回合。合计 **5,510 条正式评测回合记录**。同一场景在不同方法和权重下重复使用，50k EMA 基线在历史汇总中再次出现时只计一次。几何探针、训练日志、初始化复核与清理后的接口校验均单独统计。[EMA 清单](../experiments/train/interaction_flow/pour/seed42_100demo_50k/checkpoint_eval/summary.json) · [Raw 清单](../experiments/train/interaction_flow/pour/seed42_100demo_50k/raw_vs_ema/summary.json) · [历史评测清单](../experiments/pour_interaction_study/results.json)

历史迁移原型的实现、为该原型编写的关节回归对照、专用训练与评测脚本已移除。原始逐回合记录、阶段日志及拟合产物作为历史证据保存在本地实验目录，旧原型 checkpoint 加载依赖已移除的类。三种 InteractionFlow 的 checkpoint 仍可直接加载。清理后在 RTX 4090 上各重放了 50k EMA 的场景 28129，完整版在第 264 步首次满足条件、第 268 步成功终止，两种消融均在第 400 步超时，逐项与原记录一致。三种 40k Raw checkpoint 也各用两帧示教通过公共部署接口生成了有限的 `15 × 19` 动作，重置后输出逐元素一致。[公共部署接口](../dexmani_policy/deployment.py) · [闭环评测入口](../dexmani_policy/evaluate.py)
