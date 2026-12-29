# 视觉权重与特征缓存

按[环境说明](../UPGRADE.md)安装所需依赖，在仓库根目录运行下列命令。[下载脚本](../scripts/download_pretrained.sh)将权重保存到 `data/pretrained/`。使用和分发权重时请遵循各模型的许可条款。

## DP 和 HivePolicy

[DP](../dexmani_policy/configs/dp.yaml) 默认使用 ResNet-18，无需下载权重。[HivePolicy](../dexmani_policy/configs/hive_policy.yaml) 默认使用 DINOv2。选择 DINO 时只需下载对应权重，无需预先提取特征。

| 训练参数 | 预训练模型 | 下载命令 |
| --- | --- | --- |
| `vision=dinov2` | [DINOv2 ViT-S/14](https://huggingface.co/facebook/dinov2-small) | `./scripts/download_pretrained.sh dinov2` |
| `vision=dinov3` | [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `./scripts/download_pretrained.sh dinov3` |

## 离线特征缓存

以下示例使用 `robot_data/dexmani_sim/pour.zarr`。换任务时，给特征提取和各阶段训练命令传入相同的 `task_name`。

| 策略 | 所需权重 | 缓存路径（相对示教所在目录） | 更换训练划分后 |
| --- | --- | --- | --- |
| [VO-DP](#vo-dp) | [VGGT-1B](https://huggingface.co/facebook/VGGT-1B) | `vodp/pour.zarr` | 可复用 |
| [R3DP](#r3dp) | [VGGT-1B](https://huggingface.co/facebook/VGGT-1B)、[DINOv2 ViT-S/14 reg4](https://github.com/facebookresearch/dinov2) | `r3dp/pour.zarr` | 可复用 |
| [GAP](#gap) | [DINOv3 ViT-L/16](https://huggingface.co/PIA-SPACE-LAB/dinov3-vitl-pretrain-lvd1689m)、[Pi3](https://huggingface.co/yyfz233/Pi3) | `gap/pour_s42_n100.zarr` | 需重新提取 |

VO-DP 和 R3DP 共用 VGGT 权重，各自缓存整份示教。GAP 只缓存训练集。更换原图、特征提取权重或提取参数后，移走对应的旧缓存再提取。

### VO-DP

```bash
./scripts/download_pretrained.sh vodp
python -m dexmani_policy.datasets.preprocess.vodp
python -m dexmani_policy.train --config-name vodp
```

### R3DP

先提取 VGGT 特征，再[预训练 TFPNet](../dexmani_policy/configs/pretrain/r3dp.yaml)。图像骨干用 DINOv2 reg4 初始化。

```bash
./scripts/download_pretrained.sh r3dp
python -m dexmani_policy.datasets.preprocess.r3dp
python -m dexmani_policy.train --config-name pretrain/r3dp
```

预训练完成后，将 `PRETRAIN_DIR` 替换为该次预训练的输出目录，启动[动作策略训练](../dexmani_policy/configs/r3dp.yaml)。两阶段共用缓存，须保持训练示教、控制周期、RGB 设置和 `n_action_steps` 一致。

```bash
python -m dexmani_policy.train --config-name r3dp \
    initialization.encoder=PRETRAIN_DIR/checkpoints/latest.pt
```

### GAP

提取和训练时使用相同的示教划分。[默认配置](../dexmani_policy/configs/gap.yaml)选取 100 条训练示教。

```bash
./scripts/download_pretrained.sh gap
python -m dexmani_policy.datasets.preprocess.gap
python -m dexmani_policy.train --config-name gap
```
