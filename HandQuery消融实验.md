# Hand Query 倒水任务的基线复现与辅助监督消融

2026 年 12 月 5–7 日，我们在 DexManiSim 的 `pour` 任务上检验了三种辅助训练目标。普通 Hand Query 只学习动作流匹配。实验组还根据专家动作预测未来的手部 query、指尖力变化或近手点云变化，再用闭环倒水成功率衡量收益。

**普通 Hand Query 仍作为基线，预测指尖力变化的 E8 优先复验。** E8 在用于筛选候选的 100 个场景中成功 72 次，比同场基线少 5 次。在另外 100 个独立场景中，E8 成功 82 次，比同场基线多 12 次。两批场景的差异方向相反，且都只评测了训练种子 42 的权重，仍需检验收益能否随重新训练复现。[基线复现记录][fresh-verify] · [消融与独立复核统计][analysis]

## 实验设计

| 条件 | 主实验设置 |
| --- | --- |
| 示教与输入 | 从 150 条 `pour.zarr` 示教中按 `dataset.seed=42` 选 100 条训练，余下 50 条留作离线诊断。输入为 1,024 个 XYZ 点、腕部位姿、五指指尖位置和各指三轴触觉力。辅助标签只用这些传感器读数计算。 |
| 策略与控制 | 腕部和五个指尖形成 6 个 query。点云编码器宽 192，动作解码器为 6 层、8 头、宽 768。策略读取 2 帧观测，预测 16 步的关节动作（手臂 7 维、手部 12 维），每次执行 8 步。 |
| 优化 | 完整训练均从头更新 50,000 步，`training.seed=42`，batch size 128。AdamW 学习率为 `1e-4`，预热 500 步后余弦衰减，梯度裁剪阈值为 1.0。 |
| 历史闭环协议 | 将官方 200 个场景种子排序后用种子 42 打乱，前 100 个用于筛选，后 100 个用于独立复核，两批都与示教种子分开。各模型使用相同场景顺序、最终 EMA 权重和 10 步流匹配推理。原版 `SimRunner` 逐步读取观测，每 25 回合重建环境，关闭录像。 |

主实验沿用原版观测处理。12 月 6 日另有一组使用派生观测的 A/B/C 对照，其设置与结果单列于下文。网络参数、优化器设置和场景清单可查[基线有效配置][base-config]与[历史评测协议][protocol]。

## 77/100 的普通基线能否复现

12 月 4 日与 5 日的普通策略使用相同的 100 条示教和 27,538 个动作窗口，有效配置只在输出和日志目录上有差异。要解释两次最初报告的 77 和 70，需要同时区分**加载哪份权重**和**用哪个版本推理**。下表各格均为原 100 个场景的成功数，破折号表示缺少该组合的归档结果。[12 月 4 日原评测][old77] · [12 月 5 日原评测][old70] · [固定权重复测][old70-current]

| 普通策略的 50k EMA 权重 | `c99ac4b` 推理 | `c160d4a` 推理 | `1daab1c` 实验工作区推理 |
| --- | ---: | ---: | ---: |
| 12 月 4 日 | 77 | 77 | 78 |
| 12 月 5 日重训 | — | 70 | 77 |
| 12 月 6 日从头复现 | — | — | 77 |

- **固定权重，更换推理实现。** 12 月 5 日的同一份权重从 70 升至 77。逐场景核对，有 14 个回合由失败变为成功，7 个由成功变为失败。[固定权重逐回合结果][old70-current]
- **固定训练输入，更换注意力后端。** 对齐初始参数、前 1,000 批输入和随机数状态后，仅切换几何注意力的 SDPA 后端，query 梯度在第 4 步出现差异。在 10k 检查点，math 后端复现了 12 月 4 日的参数，默认后端复现了 12 月 5 日的参数。两组均成功 55/100，各自有 11 个对方失败的场景。[SDPA 后端对照][sdpa]
- **固定实现，从头重训。** 12 月 6 日用默认后端训练 50k 步，501 条训练日志、五个检查点的 raw 和 EMA 权重、优化器及调度器状态均与 12 月 5 日重训一致。在 `1daab1c` 工作区，两份权重的 100 条回合记录也逐条一致。后续消融采用 12 月 6 日权重。[运行配置与命令][base-provenance] · [逐项校验][fresh-verify]

## 辅助目标如何比较

原版 Foresight 用当前两帧的手部 query 和后续 8 步专家动作，预测 EMA 编码器在第 8 步得到的 query。为取得未来标签，每条示教末尾少用一个动作窗口，总数从 27,538 减至 27,438。即使训练种子相同，打乱后的首批 128 个窗口也仅有 1 个与普通基线重合。因此，普通策略与原版 Foresight 的差值同时包含采样顺序与辅助损失的影响。A0 保留原版 Foresight 的 query 头和窗口，将 query 损失权重置零，用于单独比较这一损失。[原版评测][old71] · [窗口与权重复核][pair71]

两个新目标来自对原版 Foresight 的离线诊断。把未来腕部位姿和指尖位置替换为当前值，query 与完整目标的平均余弦距离为 0.0947，只替换触觉时为 0.00027。另有 3,679 个窗口在未来 8 步内出现过超阈值的力变化，其中 782 个（21.3%）到第 8 步已回落。因此，E8 取整段动作中的力变化峰值，G4 则直接测量近手几何变化。[传感器与时间窗口诊断][legacy-probe]

| 模型 | 训练时的辅助目标 | 损失权重 | 动作窗口 | 原场景成功数 / 100 | 独立场景成功数 / 100 |
| --- | --- | ---: | ---: | ---: | ---: |
| 普通 Hand Query | 仅动作流匹配 | 0 | 27,538 | **77** | 70 |
| 原版 Foresight | 第 8 步的未来 query，余弦损失 | 0.05 | 27,438 | 71 | — |
| A0 | 保留原版 query 头，关闭其损失 | 0 | 27,438 | 66 | — |
| E8 触觉 | 每指在未来 8 步内，三轴力相对当前值的最大变化幅值 | 0.0020 | 27,538 | 72 | **82** |
| G4 几何 | 从当前到第 4 步，腕部和指尖附近的点云密度变化 | 0.0024 | 27,538 | 72 | — |

**标签与校准。** E8 在未来标签不完整的 100 个窗口仅屏蔽触觉损失，动作训练仍使用全部窗口。G4 在当前腕部坐标系内，围绕 6 个手部锚点沿各轴正负方向偏移 3 cm，用标准差 2.5 cm 的高斯核估计点密度。两组标签均按训练集均方根归一化，使用 Smooth L1 损失（β = 0.5）。损失权重在训练示教上预先校准，使辅助梯度约为共享编码器动作梯度的 5%。[权重校准][calibration]

**训练与推理。** E8、G4 与普通基线的主干初值、首批增强样本和首步动作损失一致。辅助头只参与训练，部署沿用普通策略的动作分支。该设计借鉴了训练期未来观测监督和基于动作的未来触觉预测。[实现核对][implementation] · [Training-Only Video Supervision](https://arxiv.org/abs/2610.34593) · [SeeingTouch-WAM](https://github.com/ZhangZhiyuanZhang/SeeingTouch/blob/main/src/seeingtouch/wam/latent_wam.py)

原版 Foresight 在 12 月 7 日复测仍为 71/100，逐回合结果与 12 月 5 日一致。当天新训练的 A0、E8、G4 各做 100 回合主评测。E8 与 G4 共同成功 62 次，各自独有 10 次成功。按实验前约定的平局规则，选 E8 与普通基线进入独立复核，各做 100 回合。表中破折号表示未做独立复核。[原版复测][pair71] · [候选选择记录][selection] · [运行时间线][events]

### 同一场景上，哪些成功发生了变化

比较方向为从左侧模型切换至右侧模型。“新增”指失败变为成功，“丢失”指成功变为失败。差值和 95% 区间的单位均为百分点。区间来自按场景配对重采样，p 值来自双侧精确 McNemar 检验。[原版 query 配对结果][pair71] · [消融配对结果][analysis]

| 场景 | 模型比较 | 新增成功 | 丢失成功 | 成功率差（95% 区间） | p 值 |
| --- | --- | ---: | ---: | --- | ---: |
| 原场景 | 普通 → 原版 Foresight | 11 | 17 | −6 [−16, +4] | 0.345 |
| 原场景 | A0 → 原版 Foresight | 16 | 11 | +5 [−5, +15] | 0.442 |
| 原场景 | 普通 → E8 | 11 | 16 | −5 [−15, +5] | 0.442 |
| 原场景 | 普通 → G4 | 12 | 17 | −5 [−15, +6] | 0.458 |
| 独立场景 | 普通 → E8 | 20 | 8 | **+12 [+2, +22]** | **0.0357** |

同一采样方式下，启用原版 query 损失的模型多成功 5 次，配对区间跨零。E8 的增益随场景集改变。两批合计 E8 为 154/200（77.0%），普通基线为 147/200（73.5%）。由于前 100 个场景参与了候选选择，合计值仅作描述。

### 离线预测是否利用了动作

在留出的 50 条示教中，每条取 32 个窗口，共 1,600 个。固定观测，改变输入辅助头的动作序列，再计算未来传感器目标的平均绝对误差（MAE）。E8 和 G4 的目标单位不同，应在同一行比较。[E8 离线诊断][offline-e8] · [G4 离线诊断][offline-g4]

| 预测目标 | 真实专家动作 | 同阶段另一条示教的动作 | 恒预测零变化 |
| --- | ---: | ---: | ---: |
| E8 指尖力变化 | **0.01249** | 0.02580 | 0.02918 |
| G4 局部点云密度变化 | **0.001866** | 0.005213 | 0.005026 |

两种目标在输入真实动作时误差都较低，说明辅助头利用了动作信息。在 50k 检查点、同样的 8 批训练样本上，原版 query、E8、G4 的加权辅助梯度范数中位数分别为共享编码器动作梯度的 5.64%、4.44%、5.24%。该测量削弱了“原版 query 的辅助梯度持续压过动作梯度”的解释。闭环收益仍需通过跨训练种子复验判断。[梯度测量][analysis]

### 派生观测下的 A/B/C 对照

12 月 6 日的另一组实验使用 `pour_sensor_v1.zarr`、固定相机位姿和 `hand_query_sensor_observations=true`。三组均使用 27,438 个动作窗口，并保留 query 头和预测第 8 步指尖力的头。A 的 69/100 是同一观测条件下 B、C 的对照值。原记录注明，派生数据当时的本地路径已失效。[A/B/C 协议][abc-protocol] · [A 组配置][abc-config] · [组内结果][abc-analysis]

| 组别 | query 损失权重 | 第 8 步指尖力损失权重 | 原场景成功数 / 100 |
| --- | ---: | ---: | ---: |
| A | 0 | 0 | 69 |
| B | 0.05 | 0 | 64 |
| C | 0.05 | 0.05 | 64 |

## 当时提出的后续实验

1. **先检验 E8 能否跨训练种子复现。** 固定 `dataset.seed=42`、同一批示教和 E8 权重系数 0.0020，用训练种子 43、44 分别成对训练普通策略与 E8。在两批场景上分别报告配对差。
2. **隔离未来 query 损失的影响。** 两组都保留普通基线的 27,538 个动作窗口，仅对缺失未来标签的位置屏蔽辅助损失。对齐辅助头初始化后的随机数状态，再比较损失权重 0 与 0.05。
3. **用回放定位接触阶段的差异。** 对照 E8 新增和丢失的成功回合，检查腕部、指尖与触觉力，判断差异最早出现在抓持、抬升还是倾倒，再决定是否调整预测步数或辅助头大小。

## 归档与复测

文中的实验链接沿用仓库根目录下的历史 `experiments/` 路径，查阅逐回合记录需要对应归档。当前配方为 `hand_query` 和 `hand_query_foresight`，E8 和 G4 属于历史实验。

- 历史主评测使用基于 `1daab1c` 的策略工作区，`dexmani_sim` 为 `01669fc`，`dexjoco` 为 `53356f2`。独立组使用历史协议中的 `confirmation_seeds`。[历史评测协议][protocol]
- **复用权重。** 归档包含普通基线与 E8 的 50k 训练 checkpoint，以及供普通推理入口使用的 E8 导出权重。历史导出校验显示，raw 和 EMA 各 263 个主干状态张量逐值一致，独立组前 4 个场景的成功标记与步数也与原记录一致。[普通基线权重][base-ckpt] · [E8 训练权重][e8-full] · [E8 推理权重][e8-export] · [导出校验][export-check] · [4 回合复测][smoke]

当前可用 `python -m dexmani_policy.train --config-name=hand_query_foresight task_name=pour agent.foresight.enabled=false` 启动关闭 Foresight 的消融。两组都使用 `hand_query_foresight` 配方共享同一采样窗口约束。[训练入口](README.md#训练)

启用 Foresight 时，至少一个辅助损失权重须大于零。`agent.foresight.loss_weight` 控制未来 query 的余弦损失，正值需要 EMA 观测编码器。`agent.foresight.force_loss_weight` 为正时，同一个预测器通过指尖力预测头接受监督。只训练力目标时，将 query 权重设为零即可，`training.use_ema` 可独立控制权重平滑。

[fresh-verify]: experiments/train/hand_query/pour/seed42_100demos_50k_current_default_20261206/verification.json
[analysis]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/analysis.json
[base-config]: experiments/train/hand_query/pour/seed42_100demos_50k_current_default_20261206/config.yaml
[protocol]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/protocol.json
[old77]: experiments/train/hand_query/pour/seed42_100demos_50k/eval/seed42_100ep/result_details.json
[old70]: experiments/train/hand_query/pour/seed42_100demos_50k_rerun_20261205/eval/seed42_100ep/result_details.json
[old71]: experiments/train/hand_query_foresight/pour/seed42_100demos_50k/eval/seed42_100ep/result_details.json
[pair71]: experiments/train/hand_query_foresight/pour/seed42_100demos_50k/eval/recheck_current_seed42_100ep_20261207/paired_comparison.json
[old70-current]: experiments/train/hand_query/pour/seed42_100demos_50k_rerun_20261205/eval/recheck_workspace_1daab1c_seed42_100ep/result_details.json
[sdpa]: experiments/train/hand_query/pour/sdpa_audit_seed42_100demos_10k_20261206/comparison.json
[base-provenance]: experiments/train/hand_query/pour/seed42_100demos_50k_current_default_20261206/provenance.json
[abc-protocol]: experiments/train/hand_query_foresight/pour/sensor_abc_seed42_100demos_50k/protocol.json
[abc-config]: experiments/train/hand_query_foresight/pour/sensor_abc_seed42_100demos_50k/A_fm/config.yaml
[abc-analysis]: experiments/train/hand_query_foresight/pour/sensor_abc_seed42_100demos_50k/analysis.json
[legacy-probe]: experiments/train/hand_query_foresight/pour/seed42_100demos_50k/eval/recheck_current_seed42_100ep_20261207/heldout_probe.json
[implementation]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/implementation_checks.json
[calibration]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/calibration.json
[events]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/events.jsonl
[selection]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/selection.json
[offline-e8]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/offline/E8_contact.json
[offline-g4]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/offline/G4_geometry.json
[base-ckpt]: experiments/train/hand_query/pour/seed42_100demos_50k_current_default_20261206/checkpoints/step_00050000.pt
[e8-full]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/E8_contact/checkpoints/step_00050000.pt
[e8-export]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/E8_contact_inference_50k.pt
[export-check]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/inference_export.json
[smoke]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/deployment_smoke/result_details.json
