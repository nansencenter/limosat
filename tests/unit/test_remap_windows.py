import cv2
import numpy as np

from limosat import imagery


def test_windowed_remap_equals_one_remap(monkeypatch):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (300, 400), dtype=np.uint8)
    sample_y, sample_x = np.meshgrid(np.linspace(-5, 305, 120), np.linspace(-5, 405, 90), indexing="ij")
    sample_x = sample_x + rng.normal(0, 0.3, sample_x.shape)
    finite = np.ones(sample_x.shape, bool)
    finite[::17, ::13] = False
    expected = cv2.remap(
        image,
        np.where(finite, sample_x, -1).astype(np.float32),
        np.where(finite, sample_y, -1).astype(np.float32),
        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    # A small limit forces the output to be split into many windows.
    monkeypatch.setattr(imagery, "REMAP_SOURCE_LIMIT_PX", 37)
    got = imagery._remap_in_windows(image, sample_x, sample_y, finite, cv2.INTER_LINEAR, 0)
    np.testing.assert_array_equal(got, expected)
