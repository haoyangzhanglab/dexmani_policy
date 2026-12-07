# HandQuery 倒水实验记录（2026 年 12 月 5–7 日）

**普通 `hand_query` 在 12 月 6 日从头训练复现了 77/100。** 12 月 7 日最值得继续验证的是预测指尖力变化的 E8。它在原 100 个场景上以 72/100 低于普通基线的 77/100，在独立的 100 个场景上以 82/100 高于同场基线的 70/100。两批结果方向相反，目前保留普通策略作为基线，E8 作为跨训练种子复验的首选。[基线复现记录][fresh-verify] · [消融与独立复核统计][analysis]

## 实验设置

- **数据与输入**　任务为 `pour`。从 150 条示教中按 `dataset.seed=42` 固定抽取 100 条训练，余下 50 条用于离线诊断。主实验沿用 `pour.zarr` 和原版观测处理。策略接收 1,024 个 XYZ 点、末端位姿、五指指尖位置与各指三轴触觉力，输出 7 维手臂和 12 维手部关节动作。新辅助标签仅由示教中的这些传感器读数计算，仿真物体真值位姿未用于策略或标签。
- **网络与训练**　每帧使用腕部和五个指尖共 6 个 query。点云编码器宽度 192，动作解码器 6 层、8 头、宽度 768。读取最近 2 帧，动作序列长度 16，每次执行 8 步。完整训练均从头运行 50,000 次更新，`training.seed=42`，batch size 128，AdamW 学习率 `1e-4`，预热 500 步后余弦衰减，梯度裁剪阈值 1.0。12 月 6 日的注意力对照单独在 10k 步评测。[普通策略有效配置][base-config]
- **闭环评测**　主实验使用原版 `SimRunner` 及最终 EMA 权重，流匹配推理 10 步，按原流程逐步采集观测，每 25 回合重建环境，关闭视频。官方 200 个场景种子排序后以 42 打乱，前 100 个作为原场景，后 100 个留作独立复核。两组互不重叠，也与示教种子分开。每个模型使用相同的场景顺序。[评测协议与种子清单][protocol]

## 12 月 5 日 · 普通策略重训与原版 Foresight

| 运行 | 动作训练窗口 | 训练目标 | 当时的闭环结果 |
|---|---:|---|---:|
| 12 月 4 日普通策略，作历史参照 | 27,538 | 动作流匹配 | 77/100 |
| 12 月 5 日普通策略重训 | 27,538 | 动作流匹配 | 70/100 |
| 12 月 5 日原版 Foresight | 27,438 | 动作流匹配，加权重 0.05 的未来 query 余弦损失 | 71/100 |

两次普通策略使用相同的 100 条示教，有效配置的差异仅在运行输出与日志所属的 `workspace` 字段。原版 Foresight 则用当前两帧的手部 query 和后续 8 步示教动作，预测 EMA 观测编码器在第 8 步产生的 query。为了取得未来标签，它从每条示教末尾各删去了一个仍可训练动作的窗口。窗口总数只减少 100 个，但在相同 seed 下重新打乱后，首批 128 个窗口只有 **1 个**与普通基线重合。因此，历史 77 与 71 的差值同时包含辅助监督和训练样本顺序的变化。[历史 77 原始结果][old77] · [普通重训 70 原始结果][old70] · [原版 Foresight 71 原始结果][old71] · [采样核对][pair71]

## 12 月 6 日 · 固定权重复测与基线复现

**同一份 12 月 5 日权重，在相同的 100 个场景上，仅切换推理实现就从 70/100 变为 77/100。** 逐场景有 14 次失败变为成功，7 次成功变为失败。下表的列表示评测代码版本，行表示被加载的权重。表内空项表示没有该组合的归档评测。[原 70 权重的工作区复测][old70-current] · [版本对照][sdpa]

| 普通策略 50k EMA 权重 | `c99ac4b` | `c160d4a` | `1daab1c` 工作区 |
|---|---:|---:|---:|
| 12 月 4 日权重，原报 77 | 77/100 | 77/100 | 78/100 |
| 12 月 5 日权重，原报 70 | — | 70/100（原报） | 77/100 |
| 12 月 6 日从头训练的权重 | — | — | 77/100 |

**训练中的数值差异也能复现。** 在初始参数、训练窗口、前 1,000 批输入和随机数状态对齐后，只切换几何注意力的 SDPA 计算后端。几何注意力 query 的梯度从第 4 步首次出现差异。10k 检查点上，强制 math 后端复现了历史 77 权重的参数，默认后端复现了历史 70 权重的参数。两组 10k 闭环均为 55/100，各有 11 个场景只在本组成功。这项对照确认了训练轨迹分化的来源，50k 同权重的 70→77 则由上表的推理复测直接测得。[注意力后端与训练轨迹审查][sdpa]

**从头运行验证了当前基线。** 12 月 6 日用默认后端从头训练 50k 步，与 12 月 5 日普通重训的 501 条训练日志逐条一致。在 10k、20k、30k、40k、50k 五个检查点上，raw 和 EMA 各 263 个状态张量、优化器与调度器状态均一致。两份权重用当前实现评测，100 条逐回合记录也全部一致。后续使用这次从头训练的权重作为普通基线。[运行环境与训练命令][base-provenance] · [逐项验证][fresh-verify]

**69/100 来自另一套历史观测实验。** 当天的 A/B/C 三组共用派生数据 `pour_sensor_v1.zarr`、27,438 个窗口，以及启用 `hand_query_sensor_observations=true`、固定相机位姿的评测配置。三组均保留 query 头和力预测头，A 将两项损失权重都设为零。该组的 69/100 适合作为 B、C 的组内对照。12 月 7 日的主实验恢复原版观测，历史派生数据的本机路径在整理本文时已失效。[A/B/C 协议][abc-protocol] · [A 组有效配置][abc-config] · [A/B/C 结果][abc-analysis]

| 派生观测实验 | query 损失权重 | 第 8 步指尖力损失权重 | 原 100 个场景 |
|---|---:|---:|---:|
| A，仅动作损失 | 0 | 0 | 69/100 |
| B，未来 query | 0.05 | 0 | 64/100 |
| C，未来 query 与指尖力 | 0.05 | 0.05 | 64/100 |

## 12 月 7 日 · Foresight 诊断与三组新实验

先用当前实现复测 12 月 5 日的原版 Foresight，结果仍为 71/100，100 条回合记录与原评测完全一致。离线检查发现，把未来腕部位姿和指尖位置替换为当前值，未来 query 与完整目标的平均余弦距离为 0.0947。单独替换触觉时，该值为 0.00027。另有 3,679 个窗口在未来 8 步内曾出现超过阈值的力变化，其中 782 个在第 8 步已回落至阈值以内（21.3%）。据此选了两个直接可观测的目标，分别检验短时接触和近手几何。[原版权重逐场景复测][pair71] · [传感器与时间窗口诊断][legacy-probe]

| 组别 | 训练目标及实施 | 动作训练窗口 | 原 100 个场景 | 独立 100 个场景 |
|---|---|---:|---:|---:|
| 普通基线 | 12 月 6 日普通权重 | 27,538 | **77/100** | 70/100 |
| 原版 Foresight | 12 月 5 日权重，query 损失权重 0.05 | 27,438 | 71/100 | — |
| A0 零权重对照 | 保留原 query 头与采样方式，query 权重为 0，力头关闭 | 27,438 | 66/100 | — |
| E8 触觉 | 根据 8 步示教动作，预测每根指尖未来 8 步相对当前三轴力的最大变化幅值，权重 0.0020 | 27,538 | 72/100 | **82/100** |
| G4 几何 | 根据 4 步示教动作，预测腕部和指尖附近从当前到第 4 步的点云密度变化，权重 0.0024 | 27,538 | 72/100 | — |

E8 的 100 个不完整未来标签只屏蔽触觉损失，动作损失仍使用全部窗口。G4 在当前腕部坐标系中固定 6 个手部锚点，沿各轴正负方向偏移 3 cm，以标准差 2.5 cm 的高斯核计算局部点密度。两个候选均使用 128 维动作嵌入和隐藏宽度 256 的辅助头。标签按训练集均方根归一化，再计算 Smooth L1 损失（β = 0.5）。系数在正式训练前用训练示教校准，使辅助梯度范数约为共享编码器动作梯度的 5%。正式训练从头初始化。两组与普通基线的主干初值、首批 128 个增强样本均相同，GPU 首步动作损失同为 1.4482558966。[实现核对][implementation] · [权重校准][calibration]

辅助头只参与训练，部署沿用普通 `hand_query` 动作分支。这个设计借鉴了训练期未来观测监督，以及用示教动作预测未来触觉表征的做法。[Training-Only Video Supervision 论文](https://arxiv.org/abs/2610.34593) · [SeeingTouch-WAM 实现](https://github.com/ZhangZhiyuanZhang/SeeingTouch/blob/main/src/seeingtouch/wam/latent_wam.py)

三组新训练共 150,000 步，各完成 100 回合主评测后均休息满 15 分钟。实验前约定 E8 与 G4 按原场景成功次数排序，平局选 E8。两者共同成功 62 次，各自独有 10 次成功，因此 E8 与普通基线进入独立复核。三组主评测和两次独立复核共 500 回合。[运行时间线][events] · [候选选择记录][selection]

### 同场景配对结果

“新增成功”表示前一个模型失败、后一个成功，“丢失成功”表示相反情况。差值和 95% 区间均以百分点计，区间按场景配对重采样，p 值来自双侧精确 McNemar 检验。[原 query 配对结果][pair71] · [全部新实验配对结果][analysis]

| 场景与比较方向 | 新增成功 | 丢失成功 | 成功率差 | 95% 区间 | p 值 |
|---|---:|---:|---:|---|---:|
| 原场景，普通 → 原版 Foresight | 11 | 17 | −6 | [−16, +4] | 0.345 |
| 原场景，A0 → 原版 Foresight | 16 | 11 | +5 | [−5, +15] | 0.442 |
| 原场景，普通 → E8 | 11 | 16 | −5 | [−15, +5] | 0.442 |
| 原场景，普通 → G4 | 12 | 17 | −5 | [−15, +6] | 0.458 |
| 独立场景，普通 → E8 | 20 | 8 | **+12** | **[+2, +22]** | **0.0357** |

原 query 头在同一采样方式下由零权重改回 0.05，点估计由 66 升至 71。区间跨过零，单次训练不足以确定收益大小。E8 在独立集取得优势，却在原场景低于基线。若合计两批，E8 为 154/200（77.0%），普通基线为 147/200（73.5%）。原场景参与了候选选择，合计仅作描述。这里的独立集基线 70/100 与 12 月 5 日原报的 70/100 对应不同评测场景。

### 辅助目标是否学到了动作信息

在 50 条未参与训练的示教上，每条取 32 个窗口，共 1,600 个。保持当前观测固定，更换辅助头接收的动作序列，比较其未来传感器目标的平均绝对误差（MAE）。E8 与 G4 的目标单位不同，每一行只比较同一目标下的输入条件。[E8 离线诊断][offline-e8] · [G4 离线诊断][offline-g4]

| 目标 MAE | 真实动作序列 | 同阶段另一条示教的动作 | 预测传感器变化为零 |
|---|---:|---:|---:|
| E8 指尖力变化 | **0.01249** | 0.02580 | 0.02918 |
| G4 局部点云密度变化 | **0.001866** | 0.005213 | 0.005026 |

两个辅助头都利用了动作信息。对相同的 8 批训练样本测量，50k 时原 query、E8、G4 在共享观测编码器上的加权辅助梯度范数中位数，分别为动作梯度的 5.64%、4.44%、5.24%。这些观测削弱了“原 query 权重过大、梯度持续压过动作学习”的解释。是否改善控制，仍取决于闭环评测。[梯度测量与逐批记录][analysis]

## 下一轮优先级

1. **复验 E8 的训练种子稳定性。** 固定 `dataset.seed=42`、同一批示教与 `λ=0.0020`，用训练 seed 43、44 分别成对训练普通策略和 E8。在两批场景上分别报告配对差，检验独立集的 +12 个百分点能否随重新训练而复现。
2. **分离旧 query 目标与采样的影响。** 让旧 query 头复用普通基线的 27,538 个动作窗口，只对缺失的未来标签屏蔽辅助损失。对齐辅助头初始化后的随机数状态，再比较 query 权重 0 与 0.05。
3. **优先检查接触阶段，再扩大网络。** 用同场景回放的腕部、指尖位置与触觉力，对照 E8 挽回和丢失的回合，确定差异最早出现在抓持、抬升还是倾倒阶段，再决定是否调整预测步数或辅助头容量。

## 权重与复测入口

普通基线与 E8 均已保留 50k 检查点。E8 另导出只含普通策略主干和归一化状态的评测权重。导出前后 raw 和 EMA 的 263 个主干状态张量分别逐值一致。在当前仓库用原版 GPU 评测入口重放独立集前 4 个场景，成功标记和步数均与原记录一致。[普通基线权重][base-ckpt] · [E8 完整训练权重][e8-full] · [E8 普通入口评测权重][e8-export] · [导出校验][export-check] · [4 回合重放][smoke]

在仓库根目录、`policy` 环境下执行以下命令可复测 E8 的原 100 个场景。复测独立集时，用协议中的 `confirmation_seeds` 作为 `--seeds` 参数替换 `--episodes 100`。实验时策略工作区基于 `1daab1c`，`dexmani_sim` 为 `01669fc`，`dexjoco` 为 `53356f2`。精确代码快照、训练参数和评测场景均已归档。[源码哈希][hashes] · [实验协议][protocol]

```bash
study=experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207
python -m dexmani_policy.evaluate --checkpoint "$study/E8_contact_inference_50k.pt" \
  --weights ema --seed 42 --episodes 100
```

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
[hashes]: experiments/train/hand_query_foresight/pour/ablation_seed42_100demos_50k_20261207/experiment_source_sha256.json
