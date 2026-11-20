"""Change HiAD crop pixels while keeping the original-image thumbnail."""
from PIL import Image
import numpy as np

from hiad.utils.split_and_gather import HRImage, HRSample


class LowDetailCropImage(HRImage):
    def __init__(self, image_path):
        super().__init__(image_path=image_path, image_size=2048)
        self.original_thumbnail = None

    def open(self):
        super().open()
        self.original_thumbnail = super().resize(512)
        self.image = np.array(
            Image.fromarray(self.original_thumbnail).resize(self.image_size, Image.Resampling.BILINEAR)
        )

    def resize(self, image_size):
        assert image_size in (512, (512, 512), [512, 512]), image_size
        assert self.original_thumbnail is not None
        return self.original_thumbnail.copy()

    def close(self):
        self.original_thumbnail = None
        super().close()


def crop_sample(image_path, crop_detail="original", **kwargs):
    image = LowDetailCropImage(image_path) if crop_detail == "low" else image_path
    return HRSample(image=image, image_size=2048, **kwargs)
