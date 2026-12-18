# 第三方模型权重

`data/pretrained/` 存放第三方发布的模型权重及配套配置。安装[项目依赖](../README.md#安装与数据准备)后，在仓库根目录按需下载。

| 模型与来源 | 视觉配置 | 下载命令 | 默认目录 |
| --- | --- | --- | --- |
| [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `vision=dinov3` | `./scripts/download_pretrained.sh dinov3` | `data/pretrained/dinov3-small/` |
| [DINOv2 ViT-S/14](https://huggingface.co/facebook/dinov2-small) | `vision=dinov2` | `./scripts/download_pretrained.sh dinov2` | `data/pretrained/dinov2-small/` |

[下载脚本](../scripts/download_pretrained.sh)默认下载 DINOv3，保存路径取自[视觉配置](../dexmani_policy/models/obs/rgb/presets.py)。已有权重时，用 `initialization.rgb=/path/to/model` 指向包含 `config.json` 和 `model.safetensors` 的目录，并选择对应的 `vision`。

权重的使用与分发请遵循各模型发布方的许可条款。
