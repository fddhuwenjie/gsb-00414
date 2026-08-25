"""Image handling module"""

import numpy as np
from PIL import Image
from typing import Optional, Tuple


class ImageRegion:
    """Represents a region of an image"""
    
    def __init__(self, image: np.ndarray, x: int = 0, y: int = 0):
        self.image = image
        self.x = x
        self.y = y
        self.height, self.width = image.shape[:2]
    
    def crop(self, x: int, y: int, width: int, height: int) -> "ImageRegion":
        cropped = self.image[y:y+height, x:x+width]
        return ImageRegion(cropped, self.x + x, self.y + y)
    
    def to_pil(self) -> Image.Image:
        return Image.fromarray(self.image)


class BvImage:
    """High-level image wrapper"""
    
    def __init__(self, source):
        if isinstance(source, np.ndarray):
            self._data = source
        elif isinstance(source, str):
            self._data = np.array(Image.open(source))
        elif isinstance(source, Image.Image):
            self._data = np.array(source)
        else:
            raise ValueError(f"Unsupported image source: {type(source)}")
    
    @property
    def data(self) -> np.ndarray:
        return self._data
    
    @property
    def size(self) -> Tuple[int, int]:
        return self._data.shape[1], self._data.shape[0]
    
    def to_region(self) -> ImageRegion:
        return ImageRegion(self._data)
