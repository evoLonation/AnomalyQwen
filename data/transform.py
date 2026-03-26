from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Union, overload
from PIL import Image
import h5py
import numpy as np
from jaxtyping import Float, Bool, UInt8, Shaped, jaxtyped
from torch import Tensor, tensor
from torchvision.transforms import Compose, CenterCrop, Normalize
import torch

from common.image import normalize_image, resize_image, resize_mask
from common.image_size import ImageResize, ImageSize


ImageTransform = Callable[
    [Float[Tensor, "... C H W"]], Float[Tensor, "... C H2 W2"]
]
MaskTransform = Callable[[Bool[Tensor, "... H W"]], Bool[Tensor, "... H2 W2"]]


@dataclass
class Transform:
    resize: ImageResize | None = None
    image_transform: ImageTransform = lambda x: x
    mask_transform: MaskTransform = lambda x: x
    _created_by_factory: bool = False

    @staticmethod
    def create(
        resize: ImageResize | None = None,
        center_crop: ImageSize | None = None,
        other_transform: Any = None,
        image_normalize: Any = None,
    ) -> "Transform":
        """
        image: resize(load_size) -> to_float -> center_crop -> other_transform -> normalize
        mask: resize(load_size) -> to_bool -> center_crop -> other_transform
        """
        image_transform = [
            CenterCrop(center_crop.hw()) if center_crop is not None else lambda x: x,
            other_transform if other_transform is not None else lambda x: x,
            image_normalize if image_normalize is not None else lambda x: x,
        ]
        mask_transform = [
            CenterCrop(center_crop.hw()) if center_crop is not None else lambda x: x,
            other_transform if other_transform is not None else lambda x: x,
        ]
        return Transform(
            resize=resize,
            image_transform=Compose(image_transform),
            mask_transform=Compose(mask_transform),
            _created_by_factory=True,
        )

    @property
    def is_created_by_factory(self) -> bool:
        return self._created_by_factory

    @property
    def center_crop(self) -> ImageSize | None:
        assert (
            self._created_by_factory
        ), "center_crop is only available for Transform created by Transform.create()"
        assert isinstance(self.image_transform, Compose)
        compose = self.image_transform.transforms
        center_crop = compose[0]
        if isinstance(center_crop, CenterCrop):
            return ImageSize.fromhw(center_crop.size)  # type: ignore
        else:
            return None
    
    @center_crop.setter
    def center_crop(self, value: ImageSize | None) -> None:
        assert (
            self._created_by_factory
        ), "center_crop is only available for Transform created by Transform.create()"
        assert isinstance(self.image_transform, Compose)
        compose = self.image_transform.transforms
        if value is not None:
            compose[0] = CenterCrop(value.hw())
        else:
            compose[0] = lambda x: x

    @property
    def other_transform(self) -> Any:
        assert (
            self._created_by_factory
        ), "other_transform is only available for Transform created by Transform.create()"
        assert isinstance(self.image_transform, Compose)
        compose = self.image_transform.transforms
        other_transform = compose[1]
        return other_transform

    @jaxtyped(typechecker=None)
    def resize_and_normalize_image(
        self, image: UInt8[Tensor, "C H W"]
    ) -> Float[Tensor, "C H2 W2"]:
        if self.resize is not None:
            image = resize_image(image, self.resize)
        image = normalize_image(image)
        return image

    @jaxtyped(typechecker=None)
    def resize_mask(self, mask: Bool[Tensor, "H W"]) -> Bool[Tensor, "H2 W2"]:
        if self.resize is not None:
            mask = resize_mask(mask, self.resize)
        return mask

    @jaxtyped(typechecker=None)
    def apply_image_after_resize(
        self, image: Float[Tensor, "C H W"], index: int
    ) -> Float[Tensor, "C H2 W2"]:
        return self.image_transform(image)

    @jaxtyped(typechecker=None)
    def apply_mask_after_resize(
        self, mask: Bool[Tensor, "H W"], index: int
    ) -> Bool[Tensor, "H2 W2"]:
        return self.mask_transform(mask)

    def get_origin(self) -> "Transform":
        """
        Get a Transform that only contains resize and center_crop, without other transforms.
        """
        return Transform.create(resize=self.resize, center_crop=self.center_crop)
