# DexMani Policy 代码风格

本规范适用于项目中的 Python、Hydra YAML 和 Bash 脚本。代码应让研究者能从论文公式找到实现，沿数据流核对张量和物理量，并判断一次改动是否影响实验结果。

优先保证算法正确、实验可复现、真机动作安全和计算效率。排版与静态检查以 [pyproject.toml](pyproject.toml) 为准，研究与协作原则见 [AGENTS.md](AGENTS.md)。

## 1. 按研究问题组织代码

新增实现时，先判断它改变了实验中的哪个环节。下表中的路径均相对于 `dexmani_policy/`。

| 要回答的问题 | 代码位置 | 项目示例 |
| --- | --- | --- |
| 示教如何切分、采样和构造监督信号？ | `datasets/` | [时间窗口与填充](dexmani_policy/datasets/sequence.py)、[CordViP 专属批次](dexmani_policy/datasets/variants/cordvip.py) |
| 观测如何编码？ | `models/obs/` | [GAP 冻结视觉特征](dexmani_policy/models/obs/rgb/gap.py)与[可训练特征融合](dexmani_policy/models/obs/gap.py) |
| 物理动作如何变换、表示和恢复？ | `models/action/base.py`、`models/action/representations/` | [公共坐标变换](dexmani_policy/models/action/base.py)、[手姿码本](dexmani_policy/models/action/representations/hand_codebook.py) |
| 网络怎样利用观测条件预测动作或速度？ | `models/action/backbones/` | [GR00T DiT](dexmani_policy/models/action/backbones/gr00t_dit.py) |
| 如何构造训练目标并采样动作轨迹？ | `models/action/denoising/` | [Rectified Flow](dexmani_policy/models/action/denoising/flow.py)、[GR00T Flow Matching](dexmani_policy/models/action/denoising/gr00t_flowmatch.py) |
| 某种策略如何组合模型并输出动作？ | `policies/` | [HivePolicy](dexmani_policy/policies/hive_policy.py) |
| 如何初始化、训练、续训和导出？ | `training/` | [训练循环](dexmani_policy/training/trainer.py)、[VQ-VAE 选模与码本导出](dexmani_policy/training/pretrain/hand_codec/vqvae.py) |
| 如何加载策略、执行评测和回放？ | `deployment.py`、`evaluation/` | [物理动作推理](dexmani_policy/deployment.py)、[回放入口](dexmani_policy/evaluation/replay/episode.py) |
| 训练和部署如何共用同一套数据约定？ | `common/` | [传感器布局](dexmani_policy/common/observations.py)、[动作窗口](dexmani_policy/common/actions.py) |

- 与单个算法紧密相关的短函数放在调用方附近。具有独立职责、需要单独对照或被多个阶段复用的实现，适合独立成模块。
- 共享实现要有相同的计算语义。若复用需要在公共路径中反复判断策略名，优先保留各算法的独立实现。
- 成对的操作放在一起。例如 `ActionModel` 同时定义 `encode_actions` 和 `decode_actions`，DQ-RISE 和 CoLA-Flow 在各自策略中扩展这两个方法。

## 2. 命名体现公式、形状和物理含义

| 场景 | 约定 | 示例 |
| --- | --- | --- |
| 模块、函数、变量 | 使用 `snake_case`，函数名优先体现动作 | `hand_codebook.py`、`encode_obs`、`frame_features` |
| 类、模块级常量 | 类用 `PascalCase`，常量用 `UPPER_SNAKE_CASE` | `ActionModel`、`DEXJOCO_ACTION_DIM` |
| 局部公式 | 沿用论文中的短记号，明确预测量与目标量 | `x_t`、`t`、`dt`、`v_pred`、`v_target` |
| 跨阶段数据 | 写出用途、坐标或单位，省略上下文已表达的信息 | `physical_prefix`、`action_valid`、`control_dt_s` |

自定义名称默认不加前导下划线。保留 Python 特殊方法、框架约定名称和表示忽略值的 `_`。同一作用域中区分流时间 `t`、求解步索引 `step`、离散时间桶 `bucket` 和实际控制周期 `control_dt_s`。

在张量跨模块、合并维度或改变坐标时写清约定。例如用 `[B, T, ...]` 表示观测历史，用 `[B, H, A]` 表示完整动作窗口。这里 `B` 是批量大小，`T` 是观测步数，`H` 是窗口长度，`A` 是动作维度。图像尺寸可写作 `height`、`width`，避免与窗口长度混淆。

## 3. 让 Python 实现顺着数据流展开

### 排版与表达式

使用 4 个空格缩进，Ruff 目标行宽为 120。顶层定义之间空两行，类内方法之间空一行。函数内部按计算阶段留空行，紧密相关的运算放在一起。

当一行同时涉及特征拼接和维度变换时，先命名中间结果。[DP3](dexmani_policy/policies/dp3.py) 先拼接同一帧的点云和状态特征，再合并历史维度。

```python
frame_features = torch.cat((scene_features, state_features), dim=-1)
return rearrange(frame_features, "(b t) d -> b (t d)", t=self.n_obs_steps)
```

训练代码按目标构造、预测和损失计算分段。以下片段来自 GR00T 动作头，连续时间用于插值，整数时间桶用于网络输入。

```python
t = sample_time(actions)
noise = torch.randn_like(actions)
x_t, v_target = flow_matching_pair(actions, noise, t)
bucket = (t * self.num_timestep_buckets).long()

v_pred = self.model(x_t, bucket, prefix, visual_kv)
return F.mse_loss(v_pred.float(), v_target.float()), {}
```

**保留原有随机数调用顺序。** GR00T 先采样时间，`RectifiedFlow` 先采样噪声。交换顺序会改变同一种子下的训练样本。

### 函数、参数与类型

- 函数只接收实际使用的数据。容易混淆的同类参数用关键字传递。长调用在括号内换行，按输入、尺寸、选项等含义分组。
- 在模型构建处展开对应配置段。避免为缩短签名传入整份 `cfg`、引入包装类或用 `**kwargs` 隐藏计算依赖。
- 当一段代码有独立输入输出、能显著简化主流程时再提取函数。用职责判断拆分时机，不给函数行数和参数个数设固定上限。
- 函数和方法标注参数与返回类型。按 Python 3.10 写法使用 `list[int]`、`Tensor | None` 等类型。PyTorch 统一使用 `Tensor`、`nn.Module` 和 `F`（`torch.nn.functional`）。

[回放入口](dexmani_policy/evaluation/replay/episode.py)按位置传递场景数据，用关键字区分随机种子、图像宽高和点云选项。

```python
replay_context = replay_cls.open(
    protocol,
    state,
    seed=metadata[replay_cls.seed_key],
    width=width,
    height=height,
    model_point_cloud="model_point_cloud" in selected_modalities,
)
```

### 导入与注释

- 导入默认集中在文件顶部，按标准库、第三方库、项目模块分组，组间空一行。项目内使用从 `dexmani_policy` 开始的绝对导入。
- 仅用于静态类型检查的依赖放在 `if TYPE_CHECKING:` 下，必要时延迟求值类型注解。可选依赖和有初始化副作用的库在对应功能入口加载，保持 CLI 帮助、回放和单策略运行轻量。
- 模块和类用简短的英文文档字符串概括职责。函数按需写清形状、单位、坐标系或调用约定。Python 注释默认用英文，解释容易误改的原因，避免复述代码。

例如，完整动作窗口的当前步索引为 `n_obs_steps - 1`，与最后一帧观测对齐。[策略基类](dexmani_policy/policies/base.py)的注释解释了为什么要先解码再裁剪。一个潜变量可能对应多个物理动作步，直接裁剪潜变量会导致时间错位。

```python
# A latent decoder can expand a single token into several physical steps.
actions = self.decode_actions(prediction)
return actions[:, self.action_start_index :]
```

## 4. 配置与脚本便于复现实验

### Hydra YAML

- 使用 2 个空格缩进，同类配置保持相近的分组和键顺序，组间留空行。中文注释说明实验含义、单位和参数之间的约束。
- 每个配置项只有一个权威来源。优先使用已有配置组和插值，训练时将有效配置写入 checkpoint，续训和推理沿用该配置。
- 保留 `defaults` 的组合顺序、`_self_` 的位置、`# @package`、`_target_` 和插值表达式。移动类或函数前检查 YAML 与 checkpoint 中的引用路径。

### Bash

- 长命令按选项、输入和目标换行，续行缩进 4 个空格。保留参数顺序、引号、变量展开、重定向和错误退出行为。
- 通过 `"$@"` 转发参数。涉及远端命令时保留 [remote.sh](scripts/remote.sh) 的 `%q` 转义。内嵌 Python 时保留 [下载脚本](scripts/download_pretrained.sh) 中带引号的 `<<'PY'`，避免 Shell 提前展开内容。

## 5. 按改动范围验证

仅整理可读性时，保持公开接口、配置值、实验协议、参数注册顺序、运算顺序、张量布局和 checkpoint 键不变。保留防止数据泄漏、时间错位、数值异常和错误物理动作的必要检查。普通输入错误交给 Python、PyTorch、NumPy 或 Hydra 处理。

在仓库根目录按需运行以下检查。`--cfg job` 可查看组合后的配置，不启动训练。

```bash
ruff check dexmani_policy
ruff format --check dexmani_policy
mypy

python -m dexmani_policy.train --config-name flowmatch --cfg job
bash -n scripts/download_pretrained.sh
bash -n scripts/remote.sh
```

| 改动范围 | 优先核对 |
| --- | --- |
| 模型与采样 | 用相同权重、输入和随机种子对照损失、梯度、预测动作、张量形状、布局和精度 |
| 数据与归一化 | 核对示教划分、窗口首尾、填充掩码和统计量来源，确保验证数据未参与拟合 |
| 训练与续训 | 对照同一步的参数、优化器、学习率、EMA 和随机数状态 |
| 部署与评测 | 核对动作单位、旋转参考系、控制周期、执行步数和回放时序 |
