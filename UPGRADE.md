# Python 依赖

在项目根目录执行 `python -m pip install -r requirements.txt -e .` 安装[基础依赖](requirements.txt)。已验证的组合为 Python 3.10、PyTorch 2.4.1、torchvision 0.19.1 和 CUDA 12.4。

| 用途 | 按需安装 |
| --- | --- |
| CordViP 离线 CPU 标注 | `python -m pip install -e '.[preprocess]'` |
| Rerun 回放 `--rrd` | `python -m pip install -e '.[replay]'` |
| GAP 特征提取和推理 | 见 [GAP 权重与依赖](data/README.md#gap) |

回放导出 PNG 需要 OpenCV。仅在环境缺少 `cv2` 时，按模拟器选择一个包安装。

- DexManiSim 用 `python -m pip install opencv-contrib-python==4.11.0.86`
- DexJoCo 用 `python -m pip install opencv-python==4.11.0.86`

## 点云策略

使用 FPS 下采样或 KNN 邻域查询时需单独安装 PyTorch3D。GPU 机器先确认当前环境能访问 GPU，且 `nvcc` 与 PyTorch 的 CUDA 版本匹配，再从源码编译。

```bash
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"
python -c "import torch, pytorch3d; from pytorch3d import _C; print(pytorch3d.__version__)"
python -m pip check
```
