# Python 环境安装与更新

## 基础环境

已验证的组合为 Python 3.10、PyTorch 2.4.1、torchvision 0.19.1 和 CUDA 12.4。激活目标环境，在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt -e .
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, 'GPU available:', torch.cuda.is_available())"
python -m dexmani_policy.train --config-name dp3 task_name=pour --cfg job
```

GPU 训练前确认输出包含 `GPU available: True`。`--cfg job` 只打印 Hydra 配置，无需示教或模拟器。

[requirements.txt](requirements.txt) 固定实验使用的依赖版本，[pyproject.toml](pyproject.toml) 声明项目依赖和可选组件。依赖变更后重新执行上述命令。仅修改 Python 源码时，可编辑安装无需重装。

## 按需安装

| 使用场景 | 在对应环境执行 |
| --- | --- |
| [R3DP](data/README.md#r3dp) 全流程、[VO-DP](data/README.md#vo-dp) 特征提取和推理 | `python -m pip install -e '.[vodp]'` |
| [GAP](data/README.md#gap) 特征提取和推理 | `python -m pip install -e '.[gap]'` |
| CordViP 默认 CPU 接触标注 | `python -m pip install -e '.[preprocess]'` |
| Rerun 回放导出 `--rrd` | `python -m pip install -e '.[replay]'` |
| Ruff 与 mypy | `python -m pip install -e '.[dev]'` |

VO-DP 和 GAP 使用已有缓存训练时可跳过各自的视觉依赖。R3DP 的 TFPNet 使用 VGGT 网络模块，两阶段训练都需要 `.[vodp]`。权重下载和缓存生成见[视觉数据准备](data/README.md)。

## 点云策略

执行 FPS 下采样、KNN 邻域查询或在 CordViP 标注中使用 `--pytorch3d-normals` 时需要 PyTorch3D。DP3 输入点数不超过 `policy.encoder.num_points` 时跳过 FPS。

在 GPU 机器上先确认 `nvcc --version` 与上方输出的 `torch.version.cuda` 匹配，再用当前环境的 PyTorch 编译扩展。

```bash
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"
python -c "import torch, pytorch3d; from pytorch3d import _C; print(pytorch3d.__version__)"
python -m pip check
```

## 回放导出

导出 RGB 关键帧为 PNG 时需要 OpenCV。若当前环境缺少 `cv2`，按模拟器选择一个包。

- DexManiSim 用 `python -m pip install opencv-contrib-python==4.11.0.86`
- DexJoCo 用 `python -m pip install opencv-python==4.11.0.86`
