"""RGB presets shared by Hydra and the weight downloader."""

IMAGE_NORMALIZATION = {
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
    "interpolation": "bilinear",
}
RESNET18 = {
    **IMAGE_NORMALIZATION,
    "name": "resnet",
    "model_name": "resnet18",
    "tune_mode": "full",
    "norm_mode": "group_norm",
    "image_size": [224, 224],
    "spatial_softmax_keypoints": None,
}
DINO = {**IMAGE_NORMALIZATION, "tune_mode": "freeze", "image_size": [224, 224]}
DINOV2 = {**DINO, "name": "dinov2"}
DINOV3 = {**DINO, "name": "dinov3", "architecture": {"model_name": "vit_small_patch16_dinov3"}}

VISION_PRESETS = {
    "resnet18": {
        "initialization": {"rgb": None},
        "dataset": {
            "rgb_preprocess_size": "${..policy.encoder.rgb.image_size}",
            "rgb_resize_with_pad": True,
            "rgb_random_crop_size": 0.95,
        },
        "policy": {"encoder": {"rgb": RESNET18}},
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
