# 开源视觉权重

在仓库根目录按需运行[下载脚本](../scripts/download_pretrained.sh)。省略模型名时默认下载 DINOv2-Small。

| 权重来源 | 下载命令 | 保存目录 |
| --- | --- | --- |
| [DINOv2-Small](https://huggingface.co/facebook/dinov2-small) | `./scripts/download_pretrained.sh dinov2` | `data/pretrained/dinov2-small/` |
| [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) | `./scripts/download_pretrained.sh dinov3` | `data/pretrained/dinov3-small/` |
| [SigLIP B/16 224](https://huggingface.co/google/siglip-base-patch16-224) | `./scripts/download_pretrained.sh siglip` | `data/pretrained/siglip-base-patch16-224/` |
