# Python 依赖升级

本次 HanToken 和 PNG 回放优化没有新增训练依赖。同步代码后，在项目根目录激活原环境，按需更新。已验证的组合为 Python 3.10、PyTorch 2.4.1、torchvision 0.19.1 和 CUDA 12.4。

| 用途 | 依赖变化 | 升级操作 |
| --- | --- | --- |
| HanToken | 复用 `timm==1.0.22` 的 RoPE | 已按 [requirements.txt](requirements.txt) 安装可跳过，否则执行 `python -m pip install -r requirements.txt -e .` |
| PNG 回放 | `imageio==2.37.3` 改用 OpenCV 后端 | 模拟器通常已提供 `cv2`，缺少时按下方说明补装 |
| CordViP 离线 CPU 标注 | 新增 Numba，已验证 `numba==0.66.0`、`open3d==0.19.0` | `python -m pip install -e '.[preprocess]'` |
| Rerun 回放 `--rrd` | 新增 `rerun-sdk==0.23.1` | `python -m pip install -e '.[replay]'` |

两个 OpenCV 包共享 `cv2`，缺少时只选一条命令。

- DexManiSim 用 `python -m pip install opencv-contrib-python==4.11.0.86`
- DexJoCo 用 `python -m pip install opencv-python==4.11.0.86`

## 点云策略

PyTorch3D 从 0.7.8 升至 **0.7.9**，使用原生随机起点 FPS 和 KNN。该包需单独安装。GPU 机器先确认当前环境能访问 GPU，且 `nvcc` 与 PyTorch 的 CUDA 版本匹配，再从源码编译。

```bash
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"
python -c "import torch, pytorch3d; from pytorch3d import _C; print(pytorch3d.__version__)"
python -m pip check
```
