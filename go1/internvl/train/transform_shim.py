"""Minimal torchvision-compatible transforms used by GO-1 inference.

Only the primitives used by ``build_transform`` are implemented:
Resize (bicubic), ToTensor, Normalize, plus Lambda/RandomChoice/Compose.
"""

import random

import numpy as np
import torch
from PIL import Image


class _Lambda:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, img):
        return self.fn(img)


class _Resize:
    def __init__(self, size, interpolation=None):
        self.size = size if isinstance(size, (tuple, list)) else (size, size)

    def __call__(self, img):
        if img.size == tuple(self.size):
            return img
        return img.resize(self.size, Image.BICUBIC)


class _ToTensor:
    def __call__(self, img):
        arr = np.asarray(img, dtype=np.uint8)
        if arr.ndim == 2:
            arr = arr[..., None]
        return torch.from_numpy(np.array(arr, dtype=np.uint8, copy=True)).permute(2, 0, 1).float().div_(255.0)


class _Normalize:
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

    def __call__(self, tensor):
        return tensor.sub_(self.mean).div_(self.std)


class _RandomChoice:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        return random.choice(self.transforms)(x)


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x):
        for t in self.transforms:
            x = t(x)
        return x


Lambda = _Lambda
Resize = _Resize
ToTensor = _ToTensor
Normalize = _Normalize
RandomChoice = _RandomChoice
