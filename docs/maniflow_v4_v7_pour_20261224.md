# ManiFlow v4–v7 在 DexManiSim Pour 上的训练与评测

2026 年 12 月 24–25 日（北京时间） · 80 条示范 · 训练与抽样 seed 均为 42 · 每个版本 50,000 步

**v6 在相同的 150 个场景中成功 115 次，成功率最高，为 76.67%。** v4 成功 108 次，与 v6 相差 7 次。v7 的末段训练损失最低，实际只成功 35 次。本组实验中，训练损失和闭环表现的排序不同。

## 1　闭环成功率

| 模型 | 评测 seed 0 | 评测 seed 1 | 评测 seed 2 | 成功回合 | 成功率 | 样本标准差（百分点） | 成功平均步数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v4 | 36/50 · 72% | 35/50 · 70% | 37/50 · 74% | 108/150 | **72.00%** | 2.00 | 261.48 |
| v5 | 28/50 · 56% | 32/50 · 64% | 29/50 · 58% | 89/150 | **59.33%** | 4.16 | 260.90 |
| v6 | 37/50 · 74% | 37/50 · 74% | 41/50 · 82% | 115/150 | **76.67%** | 4.62 | 265.66 |
| v7 | 15/50 · 30% | 10/50 · 20% | 10/50 · 20% | 35/150 | **23.33%** | 5.77 | 257.37 |

四个版本均使用最终 EMA 权重。每个评测 seed 各跑 50 回合，成功率取三组等权均值，与总成功回合数除以 150 相同。标准差对三个百分数按样本公式 `sqrt(Σ(pᵢ − p̄)² / 2)` 计算，单位为百分点。每个版本只训练了一次，无法由此估计跨训练种子的波动。成功平均步数只统计成功回合中首次满足成功条件的 `steps`。

### 同一场景中的表现

| 对照模型 | 与 v6 均成功 | 仅 v6 成功 | 仅对照成功 | 均未成功 | v6 净多成功 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4 | 89 | 26 | 19 | 16 | 7 |
| v5 | 76 | 39 | 13 | 22 | 26 |
| v7 | 30 | 85 | 5 | 30 | 80 |

以 v6 和 v4 为例，26 个场景只有 v6 成功，另有 19 个场景只有 v4 成功。两者都采用逐块拼接，v6 还使用点云颜色及颜色增强。一次训练无法将差异单独归因于颜色。

## 2　模型结构与参数量

四个模型均以两帧观测为条件，使用 19 维 `joint_state`，预测 19 维关节目标 `action`。共享的 DiT-X 动作主干有 12 层、8 个注意力头，隐藏维度 768，MLP 扩展比 4，注意力 dropout 为 0.1。观测 token 的通道数均为 384。

| 模型 | 视觉输入 | 每帧内的融合方式 | 两帧 token 数 |
| --- | --- | --- | ---: |
| v4 | 1,024 × 3 · XYZ | 128 个点云块，每块拼接 288 维场景特征与 96 维状态 | 256 |
| v5 | 1,024 × 3 · XYZ | 128 个点云块加 1 个独立的 384 维状态 token | 258 |
| v6 | 1,024 × 6 · XYZRGB | 与 v4 相同的拼接，另以 0.1 概率增强点云颜色 | 256 |
| v7 | 240 × 320 · RGB | 64 个视觉查询加 1 个独立的 384 维状态 token | 130 |

v4–v6 每个点云块包含 32 个点，空间 Transformer 有 2 层、8 个头。v7 将图像等比缩放并补边到 224 × 224，融合冻结的 DINOv3 ViT-S/16 第 7、9、11 层特征，再用 2 层、6 头的查询重采样器压缩视觉序列。

| 模型 | 总参数 | 可训练 | 冻结 | 观测编码器（含冻结） | 动作解码器 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v4 | 182,961,683 | 182,961,683 | 0 | 2,803,456 | 180,158,227 |
| v5 | 182,871,059 | 182,871,059 | 0 | 2,712,832 | 180,158,227 |
| v6 | 182,962,067 | 182,962,067 | 0 | 2,803,840 | 180,158,227 |
| v7 | 206,979,603 | 185,392,659 | 21,586,944 | 26,821,376 | 180,158,227 |

按 `checkpoints/latest.pt` 中的实际模型重建，统计 `named_parameters()` 的元素数。可训练参数按 `requires_grad` 汇总，已与优化器参数名和一阶矩元素数核对。总数仅计单份策略，排除 EMA 副本、归一化缓冲区和优化器状态。v7 的冻结参数全部来自 DINOv3。

<details>
<summary>展开观测编码器各子模块参数量</summary>

| obs_encoder 子模块 | v4 | v5 | v6 | v7 |
| --- | ---: | ---: | ---: | ---: |
| `fusion` | — | — | — | 445,824 |
| `patch_encoder` | 314,624 | 314,624 | 315,008 | — |
| `resampler` | — | — | — | 4,760,064 |
| `rgb_encoder` | — | — | — | 21,586,944 |
| `scene_projection` | 110,880 | — | 110,880 | — |
| `spatial_encoder` | 2,370,432 | 2,370,432 | 2,370,432 | — |
| `state_encoder` | 7,520 | 26,240 | 7,520 | 26,240 |
| `state_norm` | — | — | — | 768 |
| `token_norm` | — | 768 | — | — |
| `token_type_embedding` | — | 768 | — | 768 |
| `visual_norm` | — | — | — | 768 |

</details>

## 3　训练损失与耗时

### 第 50,000 步与末段均值

`train/loss` 为流匹配与一致性两组均方误差之和。每批 128 个窗口，96 个计算流匹配，32 个计算 EMA 一致性，两组分别取均值后相加。日志记录第 1 步和每 100 步，共 501 条。表中末段均值取第 45,100 至 50,000 步的 50 条记录，覆盖最后 5,000 步的采样点。

| 模型 | 末步流匹配 | 末步一致性 | 末步总损失 | 末段流匹配均值 | 末段一致性均值 | 末段总损失均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v4 | 0.000738534 | 0.000284673 | 0.001023207 | 0.000675461 | 0.000468121 | 0.001143583 |
| v5 | 0.000562356 | 0.000214106 | 0.000776463 | 0.000645158 | 0.000437015 | 0.001082173 |
| v6 | 0.000607053 | 0.000285851 | 0.000892904 | 0.000576962 | 0.000402311 | 0.000979272 |
| v7 | 0.000302969 | 0.000159071 | 0.000462041 | 0.000306401 | 0.000201141 | 0.000507543 |

### 训练过程

| 训练步 | v4 | v5 | v6 | v7 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2.29127574 | 2.29127574 | 2.29127574 | 2.26870608 |
| 500 | 0.11380194 | 0.09539953 | 0.12119550 | 0.08398875 |
| 1,000 | 0.05206206 | 0.04393600 | 0.05347627 | 0.03751715 |
| 5,000 | 0.02392725 | 0.02389131 | 0.02208833 | 0.01463492 |
| 10,000 | 0.01524123 | 0.01300048 | 0.01112775 | 0.00659455 |
| 20,000 | 0.00604113 | 0.00516079 | 0.00574614 | 0.00453887 |
| 30,000 | 0.00214805 | 0.00229167 | 0.00200723 | 0.00214367 |
| 40,000 | 0.00082857 | 0.00093357 | 0.00073368 | 0.00039742 |
| 50,000 | 0.00102321 | 0.00077646 | 0.00089290 | 0.00046204 |

上表为指定更新步对应的单批总损失。下表每 1,000 步取 10 个等间距记录的算术均值，第一段取第 100、200、…、1,000 步，单独记录的第 1 步不参与分段均值。

<details>
<summary>展开全部 50 段总损失均值</summary>

| 区间结束步 | v4 | v5 | v6 | v7 |
| --- | ---: | ---: | ---: | ---: |
| 1,000 | 0.357313822 | 0.326970058 | 0.362538563 | 0.321660292 |
| 2,000 | 0.040668771 | 0.037888628 | 0.039789893 | 0.031159346 |
| 3,000 | 0.028494057 | 0.026043449 | 0.027496254 | 0.019564598 |
| 4,000 | 0.025263050 | 0.024193713 | 0.024583916 | 0.017537668 |
| 5,000 | 0.019503811 | 0.018477941 | 0.019092608 | 0.012829717 |
| 6,000 | 0.016409512 | 0.015667535 | 0.015750419 | 0.012680920 |
| 7,000 | 0.016417561 | 0.015902813 | 0.015032789 | 0.011784518 |
| 8,000 | 0.012907780 | 0.012787404 | 0.012483296 | 0.010448580 |
| 9,000 | 0.012363953 | 0.011768140 | 0.011777709 | 0.009984483 |
| 10,000 | 0.012124318 | 0.011434403 | 0.010501067 | 0.008413073 |
| 11,000 | 0.010405550 | 0.010342947 | 0.009510659 | 0.009682581 |
| 12,000 | 0.009556603 | 0.009932024 | 0.009664913 | 0.007961823 |
| 13,000 | 0.010336608 | 0.009666093 | 0.009630239 | 0.007302686 |
| 14,000 | 0.008702813 | 0.008716194 | 0.008058310 | 0.006135614 |
| 15,000 | 0.008768284 | 0.008798940 | 0.008130619 | 0.006496219 |
| 16,000 | 0.008151961 | 0.008116443 | 0.008193246 | 0.006035500 |
| 17,000 | 0.005799153 | 0.006006416 | 0.005577156 | 0.004785561 |
| 18,000 | 0.006641344 | 0.006805885 | 0.006637204 | 0.005291685 |
| 19,000 | 0.006608562 | 0.006408491 | 0.006210896 | 0.005106712 |
| 20,000 | 0.006598311 | 0.006413244 | 0.006053525 | 0.004428428 |
| 21,000 | 0.005590284 | 0.005348705 | 0.005186171 | 0.005446263 |
| 22,000 | 0.005522551 | 0.005138683 | 0.005071686 | 0.004682205 |
| 23,000 | 0.004819094 | 0.004888037 | 0.004679020 | 0.003603467 |
| 24,000 | 0.004907215 | 0.004966183 | 0.004509050 | 0.004093526 |
| 25,000 | 0.004849715 | 0.004666746 | 0.004127327 | 0.002897556 |
| 26,000 | 0.004506162 | 0.004428878 | 0.004145940 | 0.003166893 |
| 27,000 | 0.004314842 | 0.004151619 | 0.003947929 | 0.002985979 |
| 28,000 | 0.003066136 | 0.003176877 | 0.003015242 | 0.003066578 |
| 29,000 | 0.003491574 | 0.003720812 | 0.003449281 | 0.002405708 |
| 30,000 | 0.003255065 | 0.003189815 | 0.002956700 | 0.002646940 |
| 31,000 | 0.003125270 | 0.003163524 | 0.002885278 | 0.002346384 |
| 32,000 | 0.002775361 | 0.002983818 | 0.002813358 | 0.002021639 |
| 33,000 | 0.002413394 | 0.002364926 | 0.002219210 | 0.001999819 |
| 34,000 | 0.002936400 | 0.002941693 | 0.002860017 | 0.001847110 |
| 35,000 | 0.002220678 | 0.002224747 | 0.002229098 | 0.001325450 |
| 36,000 | 0.002022657 | 0.001982764 | 0.001907463 | 0.001296565 |
| 37,000 | 0.001933824 | 0.001757614 | 0.001615649 | 0.001063769 |
| 38,000 | 0.001885140 | 0.001726483 | 0.001631016 | 0.001140617 |
| 39,000 | 0.001380615 | 0.001208033 | 0.001103826 | 0.001085954 |
| 40,000 | 0.001567788 | 0.001495531 | 0.001441372 | 0.000888503 |
| 41,000 | 0.001407225 | 0.001361370 | 0.001389076 | 0.000703192 |
| 42,000 | 0.001978991 | 0.001997979 | 0.001873371 | 0.000800528 |
| 43,000 | 0.001520235 | 0.001516414 | 0.001438517 | 0.000775744 |
| 44,000 | 0.001294803 | 0.001253955 | 0.001227971 | 0.000875333 |
| 45,000 | 0.001343417 | 0.001213190 | 0.001231697 | 0.000588560 |
| 46,000 | 0.001405239 | 0.001311664 | 0.001241627 | 0.000512534 |
| 47,000 | 0.000962251 | 0.000891352 | 0.000817081 | 0.000409964 |
| 48,000 | 0.001288021 | 0.001297410 | 0.001109212 | 0.000480805 |
| 49,000 | 0.000977779 | 0.000932967 | 0.000847482 | 0.000581784 |
| 50,000 | 0.001084623 | 0.000977473 | 0.000880960 | 0.000552626 |

</details>

### 实际耗时

| 模型 | 训练 GPU · 编号 | 训练时长 | 训练秒数 | 平均步/秒 | 本地评测起止（北京时间） | 评测时长 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| v4 | RTX 4090 D · 0 | 04:54:15 | 17,655 | 2.83 | 12-24 22:05:38–22:14:16 | 00:08:38 |
| v5 | H200 · 7 | 03:34:21 | 12,861 | 3.89 | 12-24 20:54:32–21:10:13 | 00:15:41 |
| v6 | H200 · 0 | 03:29:40 | 12,580 | 3.97 | 12-24 21:24:47–21:39:28 | 00:14:41 |
| v7 | H200 · 7 | 03:14:14 | 11,654 | 4.29 | 12-25 00:11:50–00:21:01 | 00:09:11 |

训练时长取各 `train.log` 最后一个 `50000/50000` 进度条的 elapsed 时间，按时、分、秒表示。计时覆盖训练循环内的编译、优化和断点保存，排除循环前的数据准备、排队、传输及评测。评测起止取本地 `progress.log` 的 `Evaluating` 与 `Done`。v4 在本机训练，期间与 v5、v6 评测共享显卡。v5、v6、v7 在远端训练，GPU 负载存在差异，耗时只描述本次运行。

## 4　逐场景评测记录

每行是一个场景，共 150 行、600 个回合。`eval_seed` 是评测组，`episode_index` 为组内从 0 开始的序号，`episode_seed` 是场景标识。四个模型的三元组逐行一致。150 个场景无重复，与训练场景无交集。

**读表方法**　“成功 245/249”表示第 245 步首次满足成功条件（`steps`），第 249 步结束（`total_steps`）。“超时 —/400”表示未满足条件，`steps=null`，在第 400 步截断。以 `success` 判断成败。

| 记录类型 | 回合数 | success | failed | terminated | truncated |
| --- | ---: | --- | --- | --- | --- |
| 成功 | 347 | true | false | true | false |
| 超时 | 253 | false | false | false | true |

### 评测 seed 0

| episode_index | episode_seed | v4 | v5 | v6 | v7 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 48280 | 超时 —/400 | 成功 245/249 | 超时 —/400 | 超时 —/400 |
| 1 | 62090 | 成功 270/274 | 成功 255/259 | 成功 287/291 | 成功 264/268 |
| 2 | 16908 | 成功 251/255 | 成功 235/239 | 成功 260/264 | 成功 245/249 |
| 3 | 60270 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 4 | 52274 | 超时 —/400 | 超时 —/400 | 成功 260/264 | 超时 —/400 |
| 5 | 35469 | 成功 295/299 | 超时 —/400 | 成功 267/271 | 成功 267/271 |
| 6 | 36708 | 成功 274/278 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 7 | 63933 | 成功 276/280 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 8 | 25359 | 成功 242/246 | 成功 255/259 | 成功 239/243 | 超时 —/400 |
| 9 | 36167 | 成功 263/267 | 成功 264/268 | 成功 274/278 | 成功 251/255 |
| 10 | 12263 | 成功 255/259 | 成功 264/268 | 成功 266/270 | 成功 266/270 |
| 11 | 29868 | 超时 —/400 | 成功 273/277 | 超时 —/400 | 超时 —/400 |
| 12 | 40704 | 成功 247/251 | 超时 —/400 | 成功 240/244 | 成功 222/226 |
| 13 | 29150 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 14 | 55202 | 成功 275/279 | 成功 238/242 | 成功 284/288 | 超时 —/400 |
| 15 | 58466 | 超时 —/400 | 成功 263/267 | 成功 266/270 | 超时 —/400 |
| 16 | 61196 | 成功 263/267 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 17 | 65394 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 成功 277/281 |
| 18 | 19090 | 成功 311/315 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 19 | 22805 | 成功 260/264 | 超时 —/400 | 成功 270/274 | 超时 —/400 |
| 20 | 12626 | 成功 256/260 | 超时 —/400 | 成功 231/235 | 超时 —/400 |
| 21 | 51738 | 超时 —/400 | 超时 —/400 | 成功 264/268 | 超时 —/400 |
| 22 | 48621 | 成功 258/262 | 超时 —/400 | 成功 252/256 | 成功 233/237 |
| 23 | 34361 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 24 | 64579 | 成功 256/260 | 超时 —/400 | 成功 269/273 | 超时 —/400 |
| 25 | 41800 | 成功 247/251 | 成功 253/257 | 成功 247/251 | 成功 244/248 |
| 26 | 18778 | 成功 265/269 | 成功 248/252 | 成功 253/257 | 超时 —/400 |
| 27 | 19644 | 超时 —/400 | 成功 255/259 | 成功 248/252 | 超时 —/400 |
| 28 | 43487 | 成功 262/266 | 成功 282/286 | 成功 264/268 | 成功 260/264 |
| 29 | 42039 | 成功 257/261 | 成功 256/260 | 成功 240/244 | 超时 —/400 |
| 30 | 14721 | 成功 246/250 | 成功 243/247 | 成功 243/247 | 成功 227/231 |
| 31 | 21032 | 超时 —/400 | 成功 263/267 | 超时 —/400 | 超时 —/400 |
| 32 | 58106 | 超时 —/400 | 超时 —/400 | 成功 312/316 | 超时 —/400 |
| 33 | 13231 | 成功 234/238 | 成功 226/230 | 成功 255/259 | 超时 —/400 |
| 34 | 36237 | 成功 235/239 | 成功 242/246 | 成功 238/242 | 超时 —/400 |
| 35 | 49507 | 成功 230/234 | 成功 247/251 | 超时 —/400 | 超时 —/400 |
| 36 | 41608 | 成功 240/244 | 超时 —/400 | 成功 242/246 | 超时 —/400 |
| 37 | 53129 | 成功 280/284 | 超时 —/400 | 成功 291/295 | 超时 —/400 |
| 38 | 24265 | 成功 270/274 | 成功 256/260 | 成功 289/293 | 超时 —/400 |
| 39 | 38636 | 成功 257/261 | 成功 240/244 | 成功 232/236 | 超时 —/400 |
| 40 | 25569 | 超时 —/400 | 成功 234/238 | 成功 250/254 | 成功 244/248 |
| 41 | 63992 | 成功 276/280 | 超时 —/400 | 成功 308/312 | 超时 —/400 |
| 42 | 43248 | 成功 290/294 | 超时 —/400 | 超时 —/400 | 成功 295/299 |
| 43 | 11828 | 超时 —/400 | 成功 273/277 | 成功 264/268 | 超时 —/400 |
| 44 | 59885 | 成功 258/262 | 成功 243/247 | 成功 247/251 | 超时 —/400 |
| 45 | 38144 | 成功 267/271 | 成功 350/354 | 成功 293/297 | 成功 257/261 |
| 46 | 38398 | 成功 257/261 | 超时 —/400 | 成功 243/247 | 超时 —/400 |
| 47 | 58374 | 成功 283/287 | 成功 263/267 | 成功 259/263 | 超时 —/400 |
| 48 | 61226 | 成功 247/251 | 成功 231/235 | 成功 274/278 | 成功 290/294 |
| 49 | 52725 | 成功 278/282 | 成功 278/282 | 成功 278/282 | 超时 —/400 |

### 评测 seed 1

| episode_index | episode_seed | v4 | v5 | v6 | v7 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 23769 | 成功 255/259 | 成功 265/269 | 成功 279/283 | 超时 —/400 |
| 1 | 24830 | 成功 267/271 | 成功 259/263 | 成功 255/259 | 超时 —/400 |
| 2 | 36447 | 超时 —/400 | 成功 250/254 | 成功 281/285 | 超时 —/400 |
| 3 | 63528 | 成功 263/267 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 4 | 57782 | 超时 —/400 | 超时 —/400 | 成功 253/257 | 超时 —/400 |
| 5 | 31080 | 成功 263/267 | 成功 247/251 | 成功 298/302 | 成功 255/259 |
| 6 | 45452 | 超时 —/400 | 超时 —/400 | 成功 288/292 | 超时 —/400 |
| 7 | 54137 | 成功 276/280 | 成功 256/260 | 成功 261/265 | 超时 —/400 |
| 8 | 49368 | 超时 —/400 | 超时 —/400 | 成功 279/283 | 超时 —/400 |
| 9 | 64399 | 成功 258/262 | 成功 260/264 | 成功 288/292 | 超时 —/400 |
| 10 | 49292 | 成功 247/251 | 成功 260/264 | 成功 265/269 | 超时 —/400 |
| 11 | 55554 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 12 | 20831 | 超时 —/400 | 超时 —/400 | 成功 286/290 | 成功 265/269 |
| 13 | 16586 | 成功 240/244 | 成功 225/229 | 成功 260/264 | 超时 —/400 |
| 14 | 55518 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 15 | 26064 | 成功 258/262 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 16 | 60873 | 成功 267/271 | 成功 254/258 | 成功 267/271 | 超时 —/400 |
| 17 | 17466 | 成功 247/251 | 成功 283/287 | 成功 267/271 | 超时 —/400 |
| 18 | 42786 | 超时 —/400 | 成功 306/310 | 成功 299/303 | 超时 —/400 |
| 19 | 12917 | 成功 250/254 | 成功 254/258 | 成功 289/293 | 超时 —/400 |
| 20 | 43612 | 超时 —/400 | 成功 245/249 | 超时 —/400 | 超时 —/400 |
| 21 | 45180 | 成功 289/293 | 成功 308/312 | 超时 —/400 | 成功 249/253 |
| 22 | 22403 | 成功 385/389 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 23 | 38733 | 超时 —/400 | 成功 292/296 | 成功 338/342 | 超时 —/400 |
| 24 | 55939 | 成功 274/278 | 超时 —/400 | 成功 270/274 | 超时 —/400 |
| 25 | 46627 | 成功 278/282 | 成功 286/290 | 成功 288/292 | 超时 —/400 |
| 26 | 41358 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 27 | 19891 | 成功 227/231 | 成功 240/244 | 成功 244/248 | 超时 —/400 |
| 28 | 27837 | 成功 245/249 | 成功 253/257 | 成功 243/247 | 超时 —/400 |
| 29 | 41941 | 成功 251/255 | 成功 258/262 | 成功 253/257 | 成功 247/251 |
| 30 | 21079 | 成功 256/260 | 成功 241/245 | 成功 243/247 | 超时 —/400 |
| 31 | 17395 | 成功 281/285 | 成功 307/311 | 成功 279/283 | 超时 —/400 |
| 32 | 51071 | 成功 258/262 | 超时 —/400 | 成功 247/251 | 超时 —/400 |
| 33 | 54808 | 成功 239/243 | 成功 247/251 | 成功 242/246 | 超时 —/400 |
| 34 | 11198 | 成功 265/269 | 成功 358/362 | 成功 269/273 | 成功 257/261 |
| 35 | 23687 | 成功 255/259 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 36 | 18447 | 成功 264/268 | 成功 247/251 | 成功 251/255 | 超时 —/400 |
| 37 | 63894 | 成功 236/240 | 超时 —/400 | 超时 —/400 | 成功 242/246 |
| 38 | 12564 | 超时 —/400 | 超时 —/400 | 成功 255/259 | 超时 —/400 |
| 39 | 49340 | 超时 —/400 | 成功 265/269 | 成功 306/310 | 超时 —/400 |
| 40 | 15732 | 成功 266/270 | 超时 —/400 | 成功 258/262 | 成功 273/277 |
| 41 | 47602 | 成功 264/268 | 成功 243/247 | 超时 —/400 | 成功 261/265 |
| 42 | 37754 | 成功 253/257 | 成功 262/266 | 成功 251/255 | 超时 —/400 |
| 43 | 52514 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 44 | 30266 | 成功 264/268 | 成功 270/274 | 超时 —/400 | 超时 —/400 |
| 45 | 13148 | 成功 271/275 | 成功 242/246 | 成功 272/276 | 超时 —/400 |
| 46 | 64415 | 超时 —/400 | 成功 269/273 | 成功 273/277 | 成功 283/287 |
| 47 | 43892 | 成功 275/279 | 成功 268/272 | 成功 273/277 | 成功 236/240 |
| 48 | 30130 | 成功 262/266 | 超时 —/400 | 成功 270/274 | 超时 —/400 |
| 49 | 30968 | 成功 256/260 | 成功 273/277 | 成功 288/292 | 超时 —/400 |

### 评测 seed 2

| episode_index | episode_seed | v4 | v5 | v6 | v7 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 43504 | 成功 278/282 | 超时 —/400 | 成功 264/268 | 超时 —/400 |
| 1 | 21945 | 成功 255/259 | 超时 —/400 | 成功 323/327 | 超时 —/400 |
| 2 | 53868 | 超时 —/400 | 超时 —/400 | 成功 277/281 | 超时 —/400 |
| 3 | 54758 | 超时 —/400 | 超时 —/400 | 成功 306/310 | 成功 377/381 |
| 4 | 34588 | 成功 252/256 | 成功 248/252 | 超时 —/400 | 超时 —/400 |
| 5 | 64392 | 成功 289/293 | 成功 236/240 | 成功 241/245 | 超时 —/400 |
| 6 | 20622 | 成功 250/254 | 超时 —/400 | 成功 261/265 | 超时 —/400 |
| 7 | 22942 | 超时 —/400 | 超时 —/400 | 成功 269/273 | 超时 —/400 |
| 8 | 12785 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 9 | 28861 | 超时 —/400 | 成功 227/231 | 成功 242/246 | 超时 —/400 |
| 10 | 30673 | 成功 255/259 | 成功 237/241 | 成功 244/248 | 超时 —/400 |
| 11 | 29840 | 成功 240/244 | 成功 252/256 | 成功 241/245 | 超时 —/400 |
| 12 | 44211 | 成功 259/263 | 成功 262/266 | 成功 267/271 | 成功 243/247 |
| 13 | 25311 | 成功 245/249 | 成功 240/244 | 成功 259/263 | 成功 245/249 |
| 14 | 30899 | 成功 290/294 | 成功 263/267 | 成功 288/292 | 超时 —/400 |
| 15 | 33897 | 成功 247/251 | 超时 —/400 | 成功 285/289 | 超时 —/400 |
| 16 | 24440 | 成功 301/305 | 成功 283/287 | 成功 297/301 | 超时 —/400 |
| 17 | 39538 | 成功 270/274 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 18 | 56918 | 超时 —/400 | 超时 —/400 | 成功 276/280 | 超时 —/400 |
| 19 | 12453 | 成功 259/263 | 成功 271/275 | 成功 268/272 | 超时 —/400 |
| 20 | 33092 | 成功 271/275 | 成功 259/263 | 成功 262/266 | 超时 —/400 |
| 21 | 11175 | 成功 253/257 | 超时 —/400 | 成功 272/276 | 超时 —/400 |
| 22 | 48505 | 成功 234/238 | 成功 241/245 | 成功 234/238 | 成功 232/236 |
| 23 | 52203 | 成功 259/263 | 成功 258/262 | 超时 —/400 | 超时 —/400 |
| 24 | 54772 | 超时 —/400 | 超时 —/400 | 成功 252/256 | 超时 —/400 |
| 25 | 22333 | 成功 285/289 | 成功 263/267 | 成功 307/311 | 超时 —/400 |
| 26 | 56549 | 成功 262/266 | 超时 —/400 | 成功 300/304 | 超时 —/400 |
| 27 | 60636 | 成功 266/270 | 成功 263/267 | 成功 281/285 | 超时 —/400 |
| 28 | 18941 | 成功 247/251 | 成功 241/245 | 成功 253/257 | 成功 282/286 |
| 29 | 34091 | 成功 241/245 | 超时 —/400 | 成功 231/235 | 成功 255/259 |
| 30 | 64228 | 超时 —/400 | 超时 —/400 | 成功 233/237 | 超时 —/400 |
| 31 | 58009 | 成功 301/305 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 32 | 32680 | 成功 242/246 | 成功 243/247 | 成功 244/248 | 超时 —/400 |
| 33 | 27851 | 超时 —/400 | 超时 —/400 | 成功 284/288 | 超时 —/400 |
| 34 | 18935 | 成功 246/250 | 成功 244/248 | 成功 239/243 | 超时 —/400 |
| 35 | 42594 | 超时 —/400 | 超时 —/400 | 超时 —/400 | 超时 —/400 |
| 36 | 20425 | 成功 261/265 | 成功 236/240 | 成功 257/261 | 超时 —/400 |
| 37 | 60351 | 成功 310/314 | 成功 357/361 | 超时 —/400 | 超时 —/400 |
| 38 | 59582 | 超时 —/400 | 成功 264/268 | 超时 —/400 | 超时 —/400 |
| 39 | 15210 | 超时 —/400 | 成功 384/388 | 超时 —/400 | 超时 —/400 |
| 40 | 21381 | 成功 254/258 | 成功 253/257 | 成功 270/274 | 成功 234/238 |
| 41 | 24966 | 成功 253/257 | 成功 238/242 | 成功 254/258 | 成功 242/246 |
| 42 | 25346 | 成功 245/249 | 成功 246/250 | 成功 246/250 | 成功 267/271 |
| 43 | 10112 | 成功 247/251 | 成功 300/304 | 成功 267/271 | 超时 —/400 |
| 44 | 50876 | 成功 266/270 | 超时 —/400 | 成功 260/264 | 超时 —/400 |
| 45 | 16333 | 成功 246/250 | 成功 250/254 | 成功 246/250 | 成功 221/225 |
| 46 | 25246 | 成功 249/253 | 成功 254/258 | 成功 249/253 | 超时 —/400 |
| 47 | 27101 | 超时 —/400 | 超时 —/400 | 成功 282/286 | 超时 —/400 |
| 48 | 21772 | 成功 233/237 | 成功 239/243 | 成功 250/254 | 超时 —/400 |
| 49 | 25850 | 成功 243/247 | 超时 —/400 | 成功 243/247 | 超时 —/400 |

## 5　完整运行配置与原始文件

### 共同设置

训练数据来自 `robot_data/dexmani_sim/pour.zarr`。从 150 条示范中按 seed 42 选取 80 条，共 22,538 帧、21,978 个观测窗口，验证集为 0 条。每次输入 2 帧，动作窗口长度 16，包含 1 步历史。执行时每次采用预测序列的前 8 个未来动作，控制周期约 62.5 ms，推理使用 10 步。

使用 fused AdamW，`eps=1e-8`，`betas=[0.9, 0.95]`。观测编码器和动作解码器的初始学习率配置均为 0.0001，线性预热 500 步，随后余弦衰减至 0。编码器和解码器的衰减组分别使用 0.000001、0.001，其余组衰减为 0。梯度范数上限为 1。训练采用 FP32、`compile_mode=reduce-overhead`，每 20,000 步及训练结束时更新 `latest.pt`。

评测统一使用本机 RTX 4090 D 的 `cuda:0`。每组 50 个场景从 Pour 场景池无放回抽取。关节控制，桌高随机化，物体型号固定。仅 v7 读取 RGB，评测器按训练图像设置相机高 240、宽 320。未录制视频或回放。

### 文件索引

| 模型 | 训练配置 | 训练指标 | 训练日志 | 最终断点 | 评测详情 | 运行时间 |
| --- | --- | --- | --- | --- | --- | --- |
| v4 | [配置](../experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710/config.yaml) | [501 条](../experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710/metrics.jsonl) | [train.log](../experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710/train.log) | [latest.pt](../experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710/checkpoints/latest.pt) | [150 回合](../experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710/eval/pour80_s42_50k_1224_1710/result_details.json) | [progress.log](../experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710/progress.log) |
| v5 | [配置](../experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718/config.yaml) | [501 条](../experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718/metrics.jsonl) | [train.log](../experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718/train.log) | [latest.pt](../experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718/checkpoints/latest.pt) | [150 回合](../experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718/eval/pour80_s42_50k_1224_1718/result_details.json) | [progress.log](../experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718/progress.log) |
| v6 | [配置](../experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751/config.yaml) | [501 条](../experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751/metrics.jsonl) | [train.log](../experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751/train.log) | [latest.pt](../experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751/checkpoints/latest.pt) | [150 回合](../experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751/eval/pour80_s42_50k_1224_1751/result_details.json) | [progress.log](../experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751/progress.log) |
| v7 | [配置](../experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046/config.yaml) | [501 条](../experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046/metrics.jsonl) | [train.log](../experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046/train.log) | [latest.pt](../experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046/checkpoints/latest.pt) | [150 回合](../experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046/eval/pour80_s42_50k_1224_2046/result_details.json) | [progress.log](../experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046/progress.log) |

另见 [四组结果汇总 CSV](../experiments/pour80_s42_50k_1224_1710/results.csv)。以上链接指向本地实验文件。以下 YAML 逐份保留训练时的完整 `config.yaml`，已核对与各断点中的 `effective_config` 一致。`training_windows.episodes` 每行依次为示范 ID、起始帧和不含右端点的结束帧。评测 JSON 列出实际协议、权重、设备、抽样与输出设置。

### 命令与配置原文

以下为本次运行记录。命令从仓库根目录执行，训练结束后才拉取模型并在本地评测。远端使用 `scripts/remote.sh train` 同步代码，`CUDA_VISIBLE_DEVICES` 将选中的物理卡映射为进程内的 `cuda:0`，临时目录为 `/tmp`。远端解释器为 `/home/zjuri/.conda/envs/dex_policy/bin/python`，本地使用 Conda 环境 `policy`。v7 在 v5 的最终断点保存后同步并从头训练，使用 `data/pretrained/dinov3-small` 初始化视觉主干。

**复跑时请更换实验名及对应的输出路径。** 远端训练命令会同步并覆盖远端代码目录，拉取命令会写入本地同名目录。下方路径保留了原机器的目录结构。

### v4 · XYZ 点云，逐块拼接

本地目录为 `experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710`。

```bash
python -u -m dexmani_policy.train --config-name=maniflow_v4 eval=dexmani_sim task_name=pour dataset.seed=42 dataset.max_train_episodes=80 training.seed=42 training.total_steps=50000 hydra.run.dir=experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710
python -u -m dexmani_policy.evaluate experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710 --device cuda:0 --weights ema --action-steps 8 --eval-seeds 0 1 2 --episodes-per-seed 50 --output-dir experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710/eval/pour80_s42_50k_1224_1710
```

<details>
<summary>v4 · 完整训练配置 config.yaml</summary>

```yaml
horizon: 16
n_obs_steps: 2
n_action_steps: 8
dataset:
  seed: 42
  val_episodes: 0
  max_train_episodes: 80
  stream_fields: []
  sensor_modalities:
  - joint_state
  - point_cloud
  augmentation_cfg:
    pc:
      coord_noise:
        noise_std: 0.002
        prob: 1.0
    state:
      noise:
        noise_std: 0.0002
        prob: 1.0
dataloader:
  batch_size: 128
  num_workers: 8
  pin_memory: true
training:
  seed: 42
  device: cuda:0
  lr_warmup_steps: 500
  lr_min_ratio: 0.0
  cudnn_benchmark: true
  cudnn_deterministic: false
  compile_mode: reduce-overhead
  use_bfloat16: false
  max_grad_norm: 1.0
  save_interval_steps: 20000
  total_steps: 50000
  log_interval_steps: 100
output_dir: /home/zhanghaoyang/Desktop/DexMani_Policy/experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710
_target_: dexmani_policy.training.setup.train_policy
initialization:
  _target_: dexmani_policy.training.initialization.initialize_policy
normalization:
  joint_state: limits
  point_cloud: identity
  action: limits
optimizer:
  lr: 0.0001
  weight_decay: 0.001
  obs_lr: 0.0001
  obs_weight_decay: 1.0e-06
  betas:
  - 0.9
  - 0.95
ema:
  update_after_step: 0
  inv_gamma: 1.0
  power: 0.75
  min_value: 0.0
  max_value: 0.9999
policy:
  _target_: dexmani_policy.policies.maniflow_patch.ManiFlowPatchPolicy
  encoder:
    state_key: joint_state
    pc_dim: 3
    patch:
      num_points: 1024
      num_patches: 128
      group_size: 32
      context_dim: 128
      hidden_dim: 384
      token_dim: 384
      geometry_scale: 0.1
      fps_random_start: true
      point_chunk_size: 8
      checkpoint_context_mlp: true
    spatial:
      depth: 2
      num_heads: 8
      mlp_ratio: 2.0
      rope_scale: 0.05
      rope_base: 100.0
    state_out_dim: 96
  backbone:
    n_layers: 12
    hidden_dim: 768
    n_head: 8
    mlp_ratio: 4.0
    p_drop_attn: 0.1
    qkv_bias: false
    qk_norm: true
    timestep_embed_dim: 128
    target_t_embed_dim: 128
  decoder:
    action_repeat: 1
    denoise_timesteps: 10
    num_inference_steps: 10
    flow_batch_ratio: 0.75
    t_sample_mode_for_flow: beta
    t_sample_mode_for_consistency: discrete
    dt_sample_mode_for_consistency: uniform
    target_t_sample_mode: relative
  state_fusion: concat
policy_name: maniflow_v4
task_name: pour
zarr_path: /home/zhanghaoyang/Desktop/DexMani_Policy/robot_data/dexmani_sim/pour.zarr
action_key: action
env_runner:
  _target_: dexmani_policy.evaluation.runners.dexmani_sim.DexManiSimRunner
  env_kwargs:
    randomize_model_id: false
    randomize_table_height: true
training_windows:
  episodes:
  - - 101
    - 0
    - 279
  - - 349
    - 553
    - 832
  - - 460
    - 832
    - 1109
  - - 623
    - 1109
    - 1389
  - - 691
    - 1389
    - 1691
  - - 841
    - 1970
    - 2253
  - - 939
    - 2253
    - 2533
  - - 1086
    - 2826
    - 3100
  - - 1125
    - 3378
    - 3653
  - - 1133
    - 3653
    - 3936
  - - 1342
    - 5055
    - 5313
  - - 1428
    - 5611
    - 5929
  - - 1559
    - 5929
    - 6209
  - - 1792
    - 6777
    - 7065
  - - 1822
    - 7065
    - 7337
  - - 1886
    - 7337
    - 7619
  - - 1910
    - 7619
    - 7911
  - - 1950
    - 7911
    - 8220
  - - 2138
    - 9341
    - 9627
  - - 2455
    - 10497
    - 10811
  - - 2472
    - 10811
    - 11096
  - - 2987
    - 12789
    - 13069
  - - 3016
    - 13069
    - 13331
  - - 3393
    - 14152
    - 14420
  - - 3416
    - 14420
    - 14706
  - - 3518
    - 14706
    - 14979
  - - 3650
    - 15274
    - 15565
  - - 3824
    - 15840
    - 16110
  - - 3913
    - 16668
    - 16942
  - - 4213
    - 18337
    - 18606
  - - 4230
    - 18606
    - 18903
  - - 4329
    - 19171
    - 19450
  - - 4365
    - 19747
    - 20050
  - - 4391
    - 20050
    - 20324
  - - 4410
    - 20324
    - 20623
  - - 4487
    - 20623
    - 20907
  - - 4529
    - 20907
    - 21185
  - - 4532
    - 21185
    - 21463
  - - 4699
    - 22028
    - 22312
  - - 4733
    - 22312
    - 22595
  - - 4942
    - 22874
    - 23152
  - - 5000
    - 23152
    - 23444
  - - 5112
    - 23989
    - 24273
  - - 5208
    - 24273
    - 24553
  - - 5259
    - 24553
    - 24828
  - - 5313
    - 24828
    - 25125
  - - 5402
    - 25125
    - 25397
  - - 5420
    - 25397
    - 25661
  - - 5585
    - 25661
    - 25923
  - - 5605
    - 25923
    - 26202
  - - 5689
    - 26202
    - 26473
  - - 5765
    - 26473
    - 26759
  - - 6017
    - 27064
    - 27336
  - - 6141
    - 27616
    - 27890
  - - 6288
    - 28191
    - 28480
  - - 6351
    - 28480
    - 28756
  - - 6418
    - 29065
    - 29336
  - - 6446
    - 29640
    - 29927
  - - 6455
    - 29927
    - 30201
  - - 6857
    - 30482
    - 30748
  - - 6944
    - 31320
    - 31628
  - - 7075
    - 32177
    - 32446
  - - 7205
    - 32733
    - 33041
  - - 7608
    - 33876
    - 34164
  - - 7977
    - 34444
    - 34734
  - - 8012
    - 34734
    - 34999
  - - 8036
    - 34999
    - 35274
  - - 8289
    - 35274
    - 35566
  - - 8294
    - 35566
    - 35870
  - - 8423
    - 36433
    - 36720
  - - 8672
    - 36720
    - 36972
  - - 8714
    - 36972
    - 37255
  - - 8806
    - 37255
    - 37528
  - - 8963
    - 37528
    - 37813
  - - 8975
    - 37813
    - 38086
  - - 9090
    - 38086
    - 38386
  - - 9333
    - 39227
    - 39511
  - - 9536
    - 40339
    - 40608
  - - 9546
    - 40608
    - 40885
  - - 9715
    - 41163
    - 41442
  num_windows: 21978
validation_ids: []
shape_meta:
  joint_state:
  - 19
  point_cloud:
  - 1024
  - 3
  action:
  - 19
control_dt_s: 0.06250000325962901
data_processing: null
```

</details>

<details>
<summary>v4 · 评测参数与实际协议</summary>

```json
{
  "checkpoint": "checkpoints/latest.pt",
  "global_step": 50000,
  "weights": "ema",
  "protocol": {
    "simulator": "dexmani_sim",
    "task_name": "pour",
    "action_key": "action",
    "control_dt_s": 0.06250000325962901,
    "action_steps": 8,
    "inference_steps": 10,
    "compile_mode": null,
    "skip_intermediate_observations": true,
    "env_kwargs": {
      "render_mode": "rgb_array",
      "randomize_model_id": false,
      "randomize_table_height": true,
      "control_mode": "joint"
    }
  },
  "eval_seeds": [
    0,
    1,
    2
  ],
  "episodes_per_seed": 50,
  "device": "cuda:0",
  "video": false,
  "save_replay": false,
  "blend_actions": false,
  "output_dir": "experiments/maniflow_v4/pour/pour80_s42_50k_1224_1710/eval/pour80_s42_50k_1224_1710"
}
```

</details>

### v5 · XYZ 点云，独立状态 token

本地目录为 `experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718`。

```bash
GPU=7 NAME=pour80_s42_50k_1224_1718 ./scripts/remote.sh train maniflow_v5 pour eval=dexmani_sim dataset.seed=42 dataset.max_train_episodes=80 training.seed=42 training.total_steps=50000
./scripts/remote.sh pull experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718
python -u -m dexmani_policy.evaluate experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718 --device cuda:0 --weights ema --action-steps 8 --eval-seeds 0 1 2 --episodes-per-seed 50 --output-dir experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718/eval/pour80_s42_50k_1224_1718
```

<details>
<summary>v5 · 完整训练配置 config.yaml</summary>

```yaml
horizon: 16
n_obs_steps: 2
n_action_steps: 8
dataset:
  seed: 42
  val_episodes: 0
  max_train_episodes: 80
  stream_fields: []
  sensor_modalities:
  - joint_state
  - point_cloud
  augmentation_cfg:
    pc:
      coord_noise:
        noise_std: 0.002
        prob: 1.0
    state:
      noise:
        noise_std: 0.0002
        prob: 1.0
dataloader:
  batch_size: 128
  num_workers: 8
  pin_memory: true
training:
  seed: 42
  device: cuda:0
  lr_warmup_steps: 500
  lr_min_ratio: 0.0
  cudnn_benchmark: true
  cudnn_deterministic: false
  compile_mode: reduce-overhead
  use_bfloat16: false
  max_grad_norm: 1.0
  save_interval_steps: 20000
  total_steps: 50000
  log_interval_steps: 100
output_dir: /data_ssd/zhy/dexmani_policy/experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718
_target_: dexmani_policy.training.setup.train_policy
initialization:
  _target_: dexmani_policy.training.initialization.initialize_policy
normalization:
  joint_state: limits
  point_cloud: identity
  action: limits
optimizer:
  lr: 0.0001
  weight_decay: 0.001
  obs_lr: 0.0001
  obs_weight_decay: 1.0e-06
  betas:
  - 0.9
  - 0.95
ema:
  update_after_step: 0
  inv_gamma: 1.0
  power: 0.75
  min_value: 0.0
  max_value: 0.9999
policy:
  _target_: dexmani_policy.policies.maniflow_patch.ManiFlowPatchPolicy
  encoder:
    state_key: joint_state
    pc_dim: 3
    patch:
      num_points: 1024
      num_patches: 128
      group_size: 32
      context_dim: 128
      hidden_dim: 384
      token_dim: 384
      geometry_scale: 0.1
      fps_random_start: true
      point_chunk_size: 8
      checkpoint_context_mlp: true
    spatial:
      depth: 2
      num_heads: 8
      mlp_ratio: 2.0
      rope_scale: 0.05
      rope_base: 100.0
  backbone:
    n_layers: 12
    hidden_dim: 768
    n_head: 8
    mlp_ratio: 4.0
    p_drop_attn: 0.1
    qkv_bias: false
    qk_norm: true
    timestep_embed_dim: 128
    target_t_embed_dim: 128
  decoder:
    action_repeat: 1
    denoise_timesteps: 10
    num_inference_steps: 10
    flow_batch_ratio: 0.75
    t_sample_mode_for_flow: beta
    t_sample_mode_for_consistency: discrete
    dt_sample_mode_for_consistency: uniform
    target_t_sample_mode: relative
  state_fusion: token
policy_name: maniflow_v5
task_name: pour
zarr_path: /data_ssd/zhy/dexmani_policy/robot_data/dexmani_sim/pour.zarr
action_key: action
env_runner:
  _target_: dexmani_policy.evaluation.runners.dexmani_sim.DexManiSimRunner
  env_kwargs:
    randomize_model_id: false
    randomize_table_height: true
training_windows:
  episodes:
  - - 101
    - 0
    - 279
  - - 349
    - 553
    - 832
  - - 460
    - 832
    - 1109
  - - 623
    - 1109
    - 1389
  - - 691
    - 1389
    - 1691
  - - 841
    - 1970
    - 2253
  - - 939
    - 2253
    - 2533
  - - 1086
    - 2826
    - 3100
  - - 1125
    - 3378
    - 3653
  - - 1133
    - 3653
    - 3936
  - - 1342
    - 5055
    - 5313
  - - 1428
    - 5611
    - 5929
  - - 1559
    - 5929
    - 6209
  - - 1792
    - 6777
    - 7065
  - - 1822
    - 7065
    - 7337
  - - 1886
    - 7337
    - 7619
  - - 1910
    - 7619
    - 7911
  - - 1950
    - 7911
    - 8220
  - - 2138
    - 9341
    - 9627
  - - 2455
    - 10497
    - 10811
  - - 2472
    - 10811
    - 11096
  - - 2987
    - 12789
    - 13069
  - - 3016
    - 13069
    - 13331
  - - 3393
    - 14152
    - 14420
  - - 3416
    - 14420
    - 14706
  - - 3518
    - 14706
    - 14979
  - - 3650
    - 15274
    - 15565
  - - 3824
    - 15840
    - 16110
  - - 3913
    - 16668
    - 16942
  - - 4213
    - 18337
    - 18606
  - - 4230
    - 18606
    - 18903
  - - 4329
    - 19171
    - 19450
  - - 4365
    - 19747
    - 20050
  - - 4391
    - 20050
    - 20324
  - - 4410
    - 20324
    - 20623
  - - 4487
    - 20623
    - 20907
  - - 4529
    - 20907
    - 21185
  - - 4532
    - 21185
    - 21463
  - - 4699
    - 22028
    - 22312
  - - 4733
    - 22312
    - 22595
  - - 4942
    - 22874
    - 23152
  - - 5000
    - 23152
    - 23444
  - - 5112
    - 23989
    - 24273
  - - 5208
    - 24273
    - 24553
  - - 5259
    - 24553
    - 24828
  - - 5313
    - 24828
    - 25125
  - - 5402
    - 25125
    - 25397
  - - 5420
    - 25397
    - 25661
  - - 5585
    - 25661
    - 25923
  - - 5605
    - 25923
    - 26202
  - - 5689
    - 26202
    - 26473
  - - 5765
    - 26473
    - 26759
  - - 6017
    - 27064
    - 27336
  - - 6141
    - 27616
    - 27890
  - - 6288
    - 28191
    - 28480
  - - 6351
    - 28480
    - 28756
  - - 6418
    - 29065
    - 29336
  - - 6446
    - 29640
    - 29927
  - - 6455
    - 29927
    - 30201
  - - 6857
    - 30482
    - 30748
  - - 6944
    - 31320
    - 31628
  - - 7075
    - 32177
    - 32446
  - - 7205
    - 32733
    - 33041
  - - 7608
    - 33876
    - 34164
  - - 7977
    - 34444
    - 34734
  - - 8012
    - 34734
    - 34999
  - - 8036
    - 34999
    - 35274
  - - 8289
    - 35274
    - 35566
  - - 8294
    - 35566
    - 35870
  - - 8423
    - 36433
    - 36720
  - - 8672
    - 36720
    - 36972
  - - 8714
    - 36972
    - 37255
  - - 8806
    - 37255
    - 37528
  - - 8963
    - 37528
    - 37813
  - - 8975
    - 37813
    - 38086
  - - 9090
    - 38086
    - 38386
  - - 9333
    - 39227
    - 39511
  - - 9536
    - 40339
    - 40608
  - - 9546
    - 40608
    - 40885
  - - 9715
    - 41163
    - 41442
  num_windows: 21978
validation_ids: []
shape_meta:
  joint_state:
  - 19
  point_cloud:
  - 1024
  - 3
  action:
  - 19
control_dt_s: 0.06250000325962901
data_processing: null
```

</details>

<details>
<summary>v5 · 评测参数与实际协议</summary>

```json
{
  "checkpoint": "checkpoints/latest.pt",
  "global_step": 50000,
  "weights": "ema",
  "protocol": {
    "simulator": "dexmani_sim",
    "task_name": "pour",
    "action_key": "action",
    "control_dt_s": 0.06250000325962901,
    "action_steps": 8,
    "inference_steps": 10,
    "compile_mode": null,
    "skip_intermediate_observations": true,
    "env_kwargs": {
      "render_mode": "rgb_array",
      "randomize_model_id": false,
      "randomize_table_height": true,
      "control_mode": "joint"
    }
  },
  "eval_seeds": [
    0,
    1,
    2
  ],
  "episodes_per_seed": 50,
  "device": "cuda:0",
  "video": false,
  "save_replay": false,
  "blend_actions": false,
  "output_dir": "experiments/maniflow_v5/pour/pour80_s42_50k_1224_1718/eval/pour80_s42_50k_1224_1718"
}
```

</details>

### v6 · XYZRGB 点云，逐块拼接

本地目录为 `experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751`。

```bash
GPU=0 NAME=pour80_s42_50k_1224_1751 ./scripts/remote.sh train maniflow_v6 pour eval=dexmani_sim dataset.seed=42 dataset.max_train_episodes=80 training.seed=42 training.total_steps=50000
./scripts/remote.sh pull experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751
python -u -m dexmani_policy.evaluate experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751 --device cuda:0 --weights ema --action-steps 8 --eval-seeds 0 1 2 --episodes-per-seed 50 --output-dir experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751/eval/pour80_s42_50k_1224_1751
```

<details>
<summary>v6 · 完整训练配置 config.yaml</summary>

```yaml
horizon: 16
n_obs_steps: 2
n_action_steps: 8
dataset:
  seed: 42
  val_episodes: 0
  max_train_episodes: 80
  stream_fields: []
  sensor_modalities:
  - joint_state
  - point_cloud
  augmentation_cfg:
    pc:
      coord_noise:
        noise_std: 0.002
        prob: 1.0
      color:
        brightness: 0.0625
        contrast: 0.1
        saturation: 0.1
        prob: 0.1
    state:
      noise:
        noise_std: 0.0002
        prob: 1.0
dataloader:
  batch_size: 128
  num_workers: 8
  pin_memory: true
training:
  seed: 42
  device: cuda:0
  lr_warmup_steps: 500
  lr_min_ratio: 0.0
  cudnn_benchmark: true
  cudnn_deterministic: false
  compile_mode: reduce-overhead
  use_bfloat16: false
  max_grad_norm: 1.0
  save_interval_steps: 20000
  total_steps: 50000
  log_interval_steps: 100
output_dir: /data_ssd/zhy/dexmani_policy/experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751
_target_: dexmani_policy.training.setup.train_policy
initialization:
  _target_: dexmani_policy.training.initialization.initialize_policy
normalization:
  joint_state: limits
  point_cloud: identity
  action: limits
optimizer:
  lr: 0.0001
  weight_decay: 0.001
  obs_lr: 0.0001
  obs_weight_decay: 1.0e-06
  betas:
  - 0.9
  - 0.95
ema:
  update_after_step: 0
  inv_gamma: 1.0
  power: 0.75
  min_value: 0.0
  max_value: 0.9999
policy:
  _target_: dexmani_policy.policies.maniflow_patch.ManiFlowPatchPolicy
  encoder:
    state_key: joint_state
    pc_dim: 6
    patch:
      num_points: 1024
      num_patches: 128
      group_size: 32
      context_dim: 128
      hidden_dim: 384
      token_dim: 384
      geometry_scale: 0.1
      fps_random_start: true
      point_chunk_size: 8
      checkpoint_context_mlp: true
    spatial:
      depth: 2
      num_heads: 8
      mlp_ratio: 2.0
      rope_scale: 0.05
      rope_base: 100.0
    state_out_dim: 96
  backbone:
    n_layers: 12
    hidden_dim: 768
    n_head: 8
    mlp_ratio: 4.0
    p_drop_attn: 0.1
    qkv_bias: false
    qk_norm: true
    timestep_embed_dim: 128
    target_t_embed_dim: 128
  decoder:
    action_repeat: 1
    denoise_timesteps: 10
    num_inference_steps: 10
    flow_batch_ratio: 0.75
    t_sample_mode_for_flow: beta
    t_sample_mode_for_consistency: discrete
    dt_sample_mode_for_consistency: uniform
    target_t_sample_mode: relative
  state_fusion: concat
policy_name: maniflow_v6
task_name: pour
zarr_path: /data_ssd/zhy/dexmani_policy/robot_data/dexmani_sim/pour.zarr
action_key: action
env_runner:
  _target_: dexmani_policy.evaluation.runners.dexmani_sim.DexManiSimRunner
  env_kwargs:
    randomize_model_id: false
    randomize_table_height: true
training_windows:
  episodes:
  - - 101
    - 0
    - 279
  - - 349
    - 553
    - 832
  - - 460
    - 832
    - 1109
  - - 623
    - 1109
    - 1389
  - - 691
    - 1389
    - 1691
  - - 841
    - 1970
    - 2253
  - - 939
    - 2253
    - 2533
  - - 1086
    - 2826
    - 3100
  - - 1125
    - 3378
    - 3653
  - - 1133
    - 3653
    - 3936
  - - 1342
    - 5055
    - 5313
  - - 1428
    - 5611
    - 5929
  - - 1559
    - 5929
    - 6209
  - - 1792
    - 6777
    - 7065
  - - 1822
    - 7065
    - 7337
  - - 1886
    - 7337
    - 7619
  - - 1910
    - 7619
    - 7911
  - - 1950
    - 7911
    - 8220
  - - 2138
    - 9341
    - 9627
  - - 2455
    - 10497
    - 10811
  - - 2472
    - 10811
    - 11096
  - - 2987
    - 12789
    - 13069
  - - 3016
    - 13069
    - 13331
  - - 3393
    - 14152
    - 14420
  - - 3416
    - 14420
    - 14706
  - - 3518
    - 14706
    - 14979
  - - 3650
    - 15274
    - 15565
  - - 3824
    - 15840
    - 16110
  - - 3913
    - 16668
    - 16942
  - - 4213
    - 18337
    - 18606
  - - 4230
    - 18606
    - 18903
  - - 4329
    - 19171
    - 19450
  - - 4365
    - 19747
    - 20050
  - - 4391
    - 20050
    - 20324
  - - 4410
    - 20324
    - 20623
  - - 4487
    - 20623
    - 20907
  - - 4529
    - 20907
    - 21185
  - - 4532
    - 21185
    - 21463
  - - 4699
    - 22028
    - 22312
  - - 4733
    - 22312
    - 22595
  - - 4942
    - 22874
    - 23152
  - - 5000
    - 23152
    - 23444
  - - 5112
    - 23989
    - 24273
  - - 5208
    - 24273
    - 24553
  - - 5259
    - 24553
    - 24828
  - - 5313
    - 24828
    - 25125
  - - 5402
    - 25125
    - 25397
  - - 5420
    - 25397
    - 25661
  - - 5585
    - 25661
    - 25923
  - - 5605
    - 25923
    - 26202
  - - 5689
    - 26202
    - 26473
  - - 5765
    - 26473
    - 26759
  - - 6017
    - 27064
    - 27336
  - - 6141
    - 27616
    - 27890
  - - 6288
    - 28191
    - 28480
  - - 6351
    - 28480
    - 28756
  - - 6418
    - 29065
    - 29336
  - - 6446
    - 29640
    - 29927
  - - 6455
    - 29927
    - 30201
  - - 6857
    - 30482
    - 30748
  - - 6944
    - 31320
    - 31628
  - - 7075
    - 32177
    - 32446
  - - 7205
    - 32733
    - 33041
  - - 7608
    - 33876
    - 34164
  - - 7977
    - 34444
    - 34734
  - - 8012
    - 34734
    - 34999
  - - 8036
    - 34999
    - 35274
  - - 8289
    - 35274
    - 35566
  - - 8294
    - 35566
    - 35870
  - - 8423
    - 36433
    - 36720
  - - 8672
    - 36720
    - 36972
  - - 8714
    - 36972
    - 37255
  - - 8806
    - 37255
    - 37528
  - - 8963
    - 37528
    - 37813
  - - 8975
    - 37813
    - 38086
  - - 9090
    - 38086
    - 38386
  - - 9333
    - 39227
    - 39511
  - - 9536
    - 40339
    - 40608
  - - 9546
    - 40608
    - 40885
  - - 9715
    - 41163
    - 41442
  num_windows: 21978
validation_ids: []
shape_meta:
  joint_state:
  - 19
  point_cloud:
  - 1024
  - 6
  action:
  - 19
control_dt_s: 0.06250000325962901
data_processing: null
```

</details>

<details>
<summary>v6 · 评测参数与实际协议</summary>

```json
{
  "checkpoint": "checkpoints/latest.pt",
  "global_step": 50000,
  "weights": "ema",
  "protocol": {
    "simulator": "dexmani_sim",
    "task_name": "pour",
    "action_key": "action",
    "control_dt_s": 0.06250000325962901,
    "action_steps": 8,
    "inference_steps": 10,
    "compile_mode": null,
    "skip_intermediate_observations": true,
    "env_kwargs": {
      "render_mode": "rgb_array",
      "randomize_model_id": false,
      "randomize_table_height": true,
      "control_mode": "joint"
    }
  },
  "eval_seeds": [
    0,
    1,
    2
  ],
  "episodes_per_seed": 50,
  "device": "cuda:0",
  "video": false,
  "save_replay": false,
  "blend_actions": false,
  "output_dir": "experiments/maniflow_v6/pour/pour80_s42_50k_1224_1751/eval/pour80_s42_50k_1224_1751"
}
```

</details>

### v7 · RGB 图像，独立状态 token

本地目录为 `experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046`。

```bash
GPU=7 NAME=pour80_s42_50k_1224_2046 ./scripts/remote.sh train maniflow_v7 pour eval=dexmani_sim dataset.seed=42 dataset.max_train_episodes=80 training.seed=42 training.total_steps=50000
./scripts/remote.sh pull experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046
python -u -m dexmani_policy.evaluate experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046 --device cuda:0 --weights ema --action-steps 8 --eval-seeds 0 1 2 --episodes-per-seed 50 --output-dir experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046/eval/pour80_s42_50k_1224_2046
```

<details>
<summary>v7 · 完整训练配置 config.yaml</summary>

```yaml
horizon: 16
n_obs_steps: 2
n_action_steps: 8
dataset:
  seed: 42
  val_episodes: 0
  max_train_episodes: 80
  stream_fields:
  - rgb
  sensor_modalities:
  - joint_state
  - rgb
  augmentation_cfg:
    state:
      noise:
        noise_std: 0.0002
        prob: 1.0
  rgb_color_aug:
    brightness: 0.15
    contrast: 0.1
    saturation: 0.1
    hue: 0.02
    grayscale_prob: 0.0
    prob: 0.1
dataloader:
  batch_size: 128
  num_workers: 8
  pin_memory: true
training:
  seed: 42
  device: cuda:0
  lr_warmup_steps: 500
  lr_min_ratio: 0.0
  cudnn_benchmark: true
  cudnn_deterministic: false
  compile_mode: reduce-overhead
  use_bfloat16: false
  max_grad_norm: 1.0
  save_interval_steps: 20000
  total_steps: 50000
  log_interval_steps: 100
output_dir: /data_ssd/zhy/dexmani_policy/experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046
_target_: dexmani_policy.training.setup.train_policy
initialization:
  _target_: dexmani_policy.training.initialization.initialize_policy
  rgb: data/pretrained/dinov3-small
normalization:
  joint_state: limits
  rgb: identity
  action: limits
optimizer:
  lr: 0.0001
  weight_decay: 0.001
  obs_lr: 0.0001
  obs_weight_decay: 1.0e-06
  betas:
  - 0.9
  - 0.95
ema:
  update_after_step: 0
  inv_gamma: 1.0
  power: 0.75
  min_value: 0.0
  max_value: 0.9999
policy:
  encoder:
    rgb:
      image_size:
      - 224
      - 224
      image_mean:
      - 0.485
      - 0.456
      - 0.406
      image_std:
      - 0.229
      - 0.224
      - 0.225
      interpolation: bilinear
      tune_mode: freeze
      name: dinov3
      architecture:
        model_name: vit_small_patch16_dinov3
      readout: patches
      out_dim: 384
      antialias: true
    state_key: joint_state
    state_out_dim: 384
    vision_batch_size: 32
    fusion:
      layer_indices:
      - 6
      - 8
      - 10
      feature_dim: 384
      output_dim: 384
    resampler:
      num_queries: 64
      num_layers: 2
      num_heads: 6
      hidden_dim: 384
      mlp_ratio: 4.0
      dropout: 0.0
    token_type_embedding: true
  _target_: dexmani_policy.policies.maniflow_v7.ManiFlowV7Policy
  backbone:
    n_layers: 12
    hidden_dim: 768
    n_head: 8
    mlp_ratio: 4.0
    p_drop_attn: 0.1
    qkv_bias: false
    qk_norm: true
    timestep_embed_dim: 128
    target_t_embed_dim: 128
  decoder:
    action_repeat: 1
    denoise_timesteps: 10
    num_inference_steps: 10
    flow_batch_ratio: 0.75
    t_sample_mode_for_flow: beta
    t_sample_mode_for_consistency: discrete
    dt_sample_mode_for_consistency: uniform
    target_t_sample_mode: relative
policy_name: maniflow_v7
task_name: pour
zarr_path: /data_ssd/zhy/dexmani_policy/robot_data/dexmani_sim/pour.zarr
action_key: action
env_runner:
  _target_: dexmani_policy.evaluation.runners.dexmani_sim.DexManiSimRunner
  env_kwargs:
    randomize_model_id: false
    randomize_table_height: true
training_windows:
  episodes:
  - - 101
    - 0
    - 279
  - - 349
    - 553
    - 832
  - - 460
    - 832
    - 1109
  - - 623
    - 1109
    - 1389
  - - 691
    - 1389
    - 1691
  - - 841
    - 1970
    - 2253
  - - 939
    - 2253
    - 2533
  - - 1086
    - 2826
    - 3100
  - - 1125
    - 3378
    - 3653
  - - 1133
    - 3653
    - 3936
  - - 1342
    - 5055
    - 5313
  - - 1428
    - 5611
    - 5929
  - - 1559
    - 5929
    - 6209
  - - 1792
    - 6777
    - 7065
  - - 1822
    - 7065
    - 7337
  - - 1886
    - 7337
    - 7619
  - - 1910
    - 7619
    - 7911
  - - 1950
    - 7911
    - 8220
  - - 2138
    - 9341
    - 9627
  - - 2455
    - 10497
    - 10811
  - - 2472
    - 10811
    - 11096
  - - 2987
    - 12789
    - 13069
  - - 3016
    - 13069
    - 13331
  - - 3393
    - 14152
    - 14420
  - - 3416
    - 14420
    - 14706
  - - 3518
    - 14706
    - 14979
  - - 3650
    - 15274
    - 15565
  - - 3824
    - 15840
    - 16110
  - - 3913
    - 16668
    - 16942
  - - 4213
    - 18337
    - 18606
  - - 4230
    - 18606
    - 18903
  - - 4329
    - 19171
    - 19450
  - - 4365
    - 19747
    - 20050
  - - 4391
    - 20050
    - 20324
  - - 4410
    - 20324
    - 20623
  - - 4487
    - 20623
    - 20907
  - - 4529
    - 20907
    - 21185
  - - 4532
    - 21185
    - 21463
  - - 4699
    - 22028
    - 22312
  - - 4733
    - 22312
    - 22595
  - - 4942
    - 22874
    - 23152
  - - 5000
    - 23152
    - 23444
  - - 5112
    - 23989
    - 24273
  - - 5208
    - 24273
    - 24553
  - - 5259
    - 24553
    - 24828
  - - 5313
    - 24828
    - 25125
  - - 5402
    - 25125
    - 25397
  - - 5420
    - 25397
    - 25661
  - - 5585
    - 25661
    - 25923
  - - 5605
    - 25923
    - 26202
  - - 5689
    - 26202
    - 26473
  - - 5765
    - 26473
    - 26759
  - - 6017
    - 27064
    - 27336
  - - 6141
    - 27616
    - 27890
  - - 6288
    - 28191
    - 28480
  - - 6351
    - 28480
    - 28756
  - - 6418
    - 29065
    - 29336
  - - 6446
    - 29640
    - 29927
  - - 6455
    - 29927
    - 30201
  - - 6857
    - 30482
    - 30748
  - - 6944
    - 31320
    - 31628
  - - 7075
    - 32177
    - 32446
  - - 7205
    - 32733
    - 33041
  - - 7608
    - 33876
    - 34164
  - - 7977
    - 34444
    - 34734
  - - 8012
    - 34734
    - 34999
  - - 8036
    - 34999
    - 35274
  - - 8289
    - 35274
    - 35566
  - - 8294
    - 35566
    - 35870
  - - 8423
    - 36433
    - 36720
  - - 8672
    - 36720
    - 36972
  - - 8714
    - 36972
    - 37255
  - - 8806
    - 37255
    - 37528
  - - 8963
    - 37528
    - 37813
  - - 8975
    - 37813
    - 38086
  - - 9090
    - 38086
    - 38386
  - - 9333
    - 39227
    - 39511
  - - 9536
    - 40339
    - 40608
  - - 9546
    - 40608
    - 40885
  - - 9715
    - 41163
    - 41442
  num_windows: 21978
validation_ids: []
shape_meta:
  joint_state:
  - 19
  rgb:
  - 240
  - 320
  - 3
  action:
  - 19
control_dt_s: 0.06250000325962901
data_processing: null
```

</details>

<details>
<summary>v7 · 评测参数与实际协议</summary>

```json
{
  "checkpoint": "checkpoints/latest.pt",
  "global_step": 50000,
  "weights": "ema",
  "protocol": {
    "simulator": "dexmani_sim",
    "task_name": "pour",
    "action_key": "action",
    "control_dt_s": 0.06250000325962901,
    "action_steps": 8,
    "inference_steps": 10,
    "compile_mode": null,
    "skip_intermediate_observations": true,
    "env_kwargs": {
      "render_mode": "rgb_array",
      "randomize_model_id": false,
      "randomize_table_height": true,
      "control_mode": "joint",
      "camera_height": 240,
      "camera_width": 320
    }
  },
  "eval_seeds": [
    0,
    1,
    2
  ],
  "episodes_per_seed": 50,
  "device": "cuda:0",
  "video": false,
  "save_replay": false,
  "blend_actions": false,
  "output_dir": "experiments/maniflow_v7/pour/pour80_s42_50k_1224_2046/eval/pour80_s42_50k_1224_2046"
}
```

</details>
