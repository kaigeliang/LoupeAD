import cv2
import numpy as np
from PIL import Image

from loupead.geometry import rotate8


def test_rotations_match_benchmark_reference_bank():
    # The asymmetric pattern distinguishes rotation direction, center and border handling.
    y, x = np.indices((17, 17))
    pixels = np.stack((20 + 8 * x, 30 + 9 * y, 40 + 4 * x + 5 * y), axis=-1).astype(np.uint8)
    image = Image.fromarray(pixels)
    views = rotate8(image, rotation="opencv_reflect")
    demo_views = rotate8(image)

    for angle, view, demo_view in zip(range(0, 360, 45), views, demo_views, strict=True):
        matrix = cv2.getRotationMatrix2D((8.5, 8.5), angle, 1.0)
        expected = cv2.warpAffine(
            pixels, matrix, (17, 17), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_DEFAULT,
        )
        np.testing.assert_array_equal(np.asarray(view), expected)
        np.testing.assert_array_equal(demo_view, image.rotate(angle, resample=Image.Resampling.BILINEAR))
