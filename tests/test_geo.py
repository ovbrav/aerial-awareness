"""Plant a target on flat ground, project it into the image, map the pixel back: error under 2 m
at 3 altitudes and 2 pitch angles (the build plan's acceptance test)."""
import numpy as np
import pytest

from aerial.search.geo import ground_to_pixel, pixel_to_ground, to_latlon


@pytest.mark.parametrize("alt", [40, 60, 120])
@pytest.mark.parametrize("pitch", [-90, -60])
def test_round_trip_under_2m(alt, pitch):
    rng = np.random.default_rng(alt * 1000 - pitch)
    W, H, hfov = 640, 512, 45
    for _ in range(50):
        yaw = rng.uniform(0, 360)
        # a point that is in view: start from a random pixel and go to the ground
        u, v = rng.uniform(20, W - 20), rng.uniform(H * 0.3 if pitch > -90 else 20, H - 20)
        g = pixel_to_ground(u, v, W, H, hfov, pitch, yaw, alt)
        assert g is not None
        px = ground_to_pixel(g[0], g[1], W, H, hfov, pitch, yaw, alt)
        # quantise to whole pixels, as a detector would
        g2 = pixel_to_ground(round(px[0]), round(px[1]), W, H, hfov, pitch, yaw, alt)
        assert np.hypot(*(g2 - g)) < 2.0


def test_nadir_centre_is_below_drone():
    assert np.allclose(pixel_to_ground(320, 256, 640, 512, 45, -90, 37, 60), [0, 0], atol=1e-6)


def test_footprint_width_at_60m():
    # 45 deg HFOV at 60 m: footprint about 2 * 60 * tan(22.5) = 49.7 m
    left = pixel_to_ground(0, 256, 640, 512, 45, -90, 0, 60)
    right = pixel_to_ground(640, 256, 640, 512, 45, -90, 0, 60)
    assert abs(np.hypot(*(right - left)) - 49.7) < 0.2
    assert right[0] > left[0]  # yaw 0 = facing north, so image right is east


def test_latlon():
    lat, lon = to_latlon(0, 111.2, 39.0, -120.0)  # 111 m north is about 0.001 deg
    assert abs(lat - 39.001) < 1e-4 and abs(lon + 120.0) < 1e-9
