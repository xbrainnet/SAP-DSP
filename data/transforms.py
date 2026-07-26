"""Paired image transforms for normalized ViT input and raw prior input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class SAPDSPTrainTransform:
    """Apply train augmentation and return both normalized and raw tensors.

    Output shapes:
        image: Tensor [3, image_size, image_size], ImageNet normalized.
        image_raw: Tensor [3, image_size, image_size], range [0, 1].
    """

    image_size: int = 224
    resize_size: int = 256
    use_horizontal_flip: bool = False
    flip_prob: float = 0.5
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    def __post_init__(self) -> None:
        self.color_jitter = transforms.ColorJitter(
            brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02
        )
        self.normalize = transforms.Normalize(self.mean, self.std)

    def __call__(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        image = TF.resize(image, self.resize_size, interpolation=InterpolationMode.BICUBIC)
        i, j, h, w = transforms.RandomResizedCrop.get_params(
            image, scale=(0.8, 1.0), ratio=(0.75, 1.3333333333333333)
        )
        image = TF.resized_crop(
            image,
            i,
            j,
            h,
            w,
            (self.image_size, self.image_size),
            interpolation=InterpolationMode.BICUBIC,
        )
        if self.use_horizontal_flip and torch.rand(()) < self.flip_prob:
            image = TF.hflip(image)
        image = self.color_jitter(image)
        image_raw = TF.to_tensor(image)
        image_norm = self.normalize(image_raw.clone())
        return {"image": image_norm, "image_raw": image_raw}


@dataclass
class SAPDSPEvalTransform:
    """Apply deterministic evaluation preprocessing.

    Output shapes:
        image: Tensor [3, image_size, image_size], ImageNet normalized.
        image_raw: Tensor [3, image_size, image_size], range [0, 1].
    """

    image_size: int = 224
    resize_size: int = 256
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD

    def __post_init__(self) -> None:
        self.normalize = transforms.Normalize(self.mean, self.std)

    def __call__(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        image = TF.resize(image, self.resize_size, interpolation=InterpolationMode.BICUBIC)
        image = TF.center_crop(image, self.image_size)
        image_raw = TF.to_tensor(image)
        image_norm = self.normalize(image_raw.clone())
        return {"image": image_norm, "image_raw": image_raw}


def build_transforms(
    split: str,
    image_size: int = 224,
    resize_size: int = 256,
    use_horizontal_flip: bool = False,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
):
    """Build split-aware transforms.

    Horizontal flipping is disabled by default because it can corrupt text,
    UI, and document structure cues.
    """

    if split == "train":
        return SAPDSPTrainTransform(
            image_size=image_size,
            resize_size=resize_size,
            use_horizontal_flip=use_horizontal_flip,
            mean=mean,
            std=std,
        )
    return SAPDSPEvalTransform(image_size=image_size, resize_size=resize_size, mean=mean, std=std)




