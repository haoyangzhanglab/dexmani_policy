"""RGB presets shared by Hydra and the weight downloader."""

DEFAULT_NUM_KEYPOINTS = 32
IMAGE_INPUT = {
    "image_size": [224, 224],
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
    "interpolation": "bilinear",
}
RESNET18 = {
    **IMAGE_INPUT,
    "name": "resnet",
    "model_name": "resnet18",
    "tune_mode": "full",
    "norm_mode": "group_norm",
    "num_keypoints": DEFAULT_NUM_KEYPOINTS,
}
DINO = {**IMAGE_INPUT, "tune_mode": "freeze"}
DINOV2 = {**DINO, "name": "dinov2"}
DINOV3 = {**DINO, "name": "dinov3", "architecture": {"model_name": "vit_small_patch16_dinov3"}}

VISION_PRESETS = {
    "resnet18": {
        "initialization": {"rgb": None},
        "policy": {"encoder": {"rgb": RESNET18}},
    },
    "resnet18_imagenet": {
        "initialization": {"rgb": "DEFAULT"},
        "policy": {"encoder": {"rgb": {**RESNET18, "tune_mode": "freeze", "norm_mode": "frozen_bn"}}},
    },
    "dinov2": {
        "initialization": {"rgb": "data/pretrained/dinov2-small"},
        "policy": {"encoder": {"rgb": DINOV2}},
    },
    "dinov3": {
        "initialization": {"rgb": "data/pretrained/dinov3-small"},
        "policy": {"encoder": {"rgb": DINOV3}},
    },
}
