"""Turn a detection box into a position on the ground, and back.

Cast a ray from the camera through the box's bottom-centre pixel (a standing person's feet touch the
ground; at an oblique angle the box centre sits higher up) and intersect it with the ground: a flat
plane here and in the sim, a DEM march for real terrain. Local east/north metres convert to latitude
and longitude with pymap3d. DJI images store gimbal pitch, gimbal yaw and relative altitude in their
XMP metadata, so the same function works on real footage.

Conventions: pitch -90 = straight down, yaw 0 = north and clockwise, image u right and v down.
"""

from __future__ import annotations

import numpy as np


def _basis(pitch_deg, yaw_deg):
    p, y = np.radians(pitch_deg), np.radians(yaw_deg)
    fwd = np.array([np.cos(p) * np.sin(y), np.cos(p) * np.cos(y), np.sin(p)])
    right = np.array([np.cos(y), -np.sin(y), 0.0])
    up = np.cross(right, fwd)
    return fwd, right, up


def pixel_to_ground(u, v, img_w, img_h, hfov_deg, pitch_deg, yaw_deg, alt_agl):
    """Ground offset (east, north) in metres from the point under the drone. None if the ray misses."""
    fx = (img_w / 2) / np.tan(np.radians(hfov_deg) / 2)
    fwd, right, up = _basis(pitch_deg, yaw_deg)
    ray = (u - img_w / 2) / fx * right - (v - img_h / 2) / fx * up + fwd
    if ray[2] >= -1e-9:
        return None  # at or above the horizon
    t = alt_agl / -ray[2]
    return np.array([ray[0] * t, ray[1] * t])


def ground_to_pixel(e, n, img_w, img_h, hfov_deg, pitch_deg, yaw_deg, alt_agl):
    """Inverse of pixel_to_ground (used to plant targets in the sim and test the round trip)."""
    fx = (img_w / 2) / np.tan(np.radians(hfov_deg) / 2)
    fwd, right, up = _basis(pitch_deg, yaw_deg)
    d = np.array([e, n, -alt_agl])
    z = d @ fwd
    if z <= 0:
        return None
    return np.array([img_w / 2 + fx * (d @ right) / z, img_h / 2 - fx * (d @ up) / z])


def to_latlon(e, n, lat0, lon0, h0=0.0):
    import pymap3d as pm
    lat, lon, _ = pm.enu2geodetic(e, n, 0.0, lat0, lon0, h0)
    return float(lat), float(lon)


def box_to_ground(box_xyxy, img_w, img_h, hfov_deg, pitch_deg, yaw_deg, alt_agl):
    x0, y0, x1, y1 = box_xyxy
    return pixel_to_ground((x0 + x1) / 2, y1, img_w, img_h, hfov_deg, pitch_deg, yaw_deg, alt_agl)


def position_sigma_m(off_nadir_deg, alt_agl, pitch_err_deg=1.0, yaw_err_deg=5.0, gnss_m=3.0, off_centre_m=25.0):
    """Rough 1-sigma position error, used to weight detections when fusing. Grows with off-nadir angle."""
    a = np.radians(off_nadir_deg)
    tilt = alt_agl * (np.tan(a + np.radians(pitch_err_deg)) - np.tan(a))
    yaw = off_centre_m * np.sin(np.radians(yaw_err_deg))
    return float(np.sqrt(tilt ** 2 + yaw ** 2 + gnss_m ** 2))
