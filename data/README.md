# 第三方模型权重

`data/pretrained/` 仅存放第三方公开发布的模型权重、配套配置和许可文件。下载脚本与训练入口共用 [dp.yaml](../dexmani_policy/configs/dp.yaml) 中由 `vision` 选定的权重路径。

| 权重来源 | 视觉配方 | 本地目录 |
| --- | --- | --- |
| [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `vision=dinov3` | `data/pretrained/dinov3-small/` |
| [DINOv2 ViT-S/14](https://huggingface.co/facebook/dinov2-small) | `vision=dinov2` | `data/pretrained/dinov2-small/` |

安装[项目依赖](../requirements.txt)后，在仓库根目录按需运行[下载脚本](../scripts/download_pretrained.sh)。

```bash
./scripts/download_pretrained.sh dinov3  # 配合 dp vision=dinov3
./scripts/download_pretrained.sh dinov2  # 配合 dp vision=dinov2
```

已有权重时，选择对应的 `vision`，用 `initialization.rgb=/path/to/model` 指向包含 `config.json` 和 `model.safetensors` 的目录。

使用与分发权重时请遵循各模型发布方的许可条款。
