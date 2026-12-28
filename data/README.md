# 第三方模型权重

`data/pretrained/` 仅存放第三方模型权重、配套配置和许可文件。[下载脚本](../scripts/download_pretrained.sh)从 [dp.yaml](../dexmani_policy/configs/dp.yaml) 和 [gap.yaml](../dexmani_policy/configs/gap.yaml) 读取目标路径，跳过本地已有的非空文件。

| 权重来源 | 使用方式 | 本地目录 |
| --- | --- | --- |
| [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `vision=dinov3` | `data/pretrained/dinov3-small/` |
| [DINOv2 ViT-S/14](https://huggingface.co/facebook/dinov2-small) | `vision=dinov2` | `data/pretrained/dinov2-small/` |
| [DINOv3 ViT-L/16](https://huggingface.co/PIA-SPACE-LAB/dinov3-vitl-pretrain-lvd1689m) | GAP 语义特征 | `data/pretrained/dinov3-large/` |
| [Pi3](https://huggingface.co/yyfz233/Pi3) | GAP 几何特征 | `data/pretrained/pi3/` |

## DP 和 HivePolicy

安装[项目依赖](../requirements.txt)后，在仓库根目录按需下载。

```bash
./scripts/download_pretrained.sh dinov3  # 配合 dp vision=dinov3
./scripts/download_pretrained.sh dinov2  # 配合 dp vision=dinov2
```

已有权重时，选择对应的 `vision`，用 `initialization.rgb=/path/to/model` 指向包含 `config.json` 和 `model.safetensors` 的目录。

## GAP

离线特征提取和在线推理使用 `timm` 与独立的 [Pi3 Python 包](https://github.com/yyfz/Pi3)。无需克隆 GAP 仓库。首次使用时在仓库根目录运行以下命令。

```bash
python -m pip install -e '.[gap]'
./scripts/download_pretrained.sh gap
python -m dexmani_policy.datasets.preprocess.gap task_name=pour
python -m dexmani_policy.train --config-name gap task_name=pour
```

使用已有权重时，`policy.encoder.rgb.dinov3_weights_path` 指向原始 ViT-L/16 的 `.pth` 文件，`policy.encoder.rgb.pi3_model_name_or_path` 指向包含 `config.json` 和 `model.safetensors` 的目录。

训练和续训从示范 Zarr 旁的 `gap/` 读取特征缓存，训练机只需基础依赖、示范和缓存。提取与训练时的示范划分、权重路径和提取参数须一致。

使用与分发权重时请遵循各模型发布方的许可条款。
