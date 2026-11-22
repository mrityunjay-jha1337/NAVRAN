import math
import pytest
import os
import sys

_TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TRAIN_DIR not in sys.path:
    sys.path.insert(0, _TRAIN_DIR)

from road_math import (
    fract,
    hash1,
    grad_noise_1d,
    get_procedural_road_curve,
    get_procedural_road_elevation,
    compute_ray_distance_to_road_edge,
    get_distance_to_centerline,
)


def test_fract():
    assert math.isclose(fract(4.25), 0.25)
    assert math.isclose(fract(10.0), 0.0)
    assert math.isclose(fract(-0.25), 0.75)


def test_hash1_bounds():
    for p in [-100.5, 0.0, 1.337, 42.0, 9999.9]:
        h = hash1(p, seed=1337.0)
        assert -1.0 <= h <= 1.0


def test_grad_noise_1d_continuity():
    val1, deriv1 = grad_noise_1d(12.34, seed=1170.0)
    val2, deriv2 = grad_noise_1d(12.3401, seed=1170.0)
    assert abs(val1 - val2) < 1e-3
    assert abs(deriv1 - deriv2) < 1e-2


def test_road_curve_flat_spawn_plateau():
    seed = 1170.0
    for x in [-39.0, -10.0, 0.0, 15.0, 39.0]:
        z, dz = get_procedural_road_curve(x, seed)
        y = get_procedural_road_elevation(x, seed)
        assert z == 0.0, f"Expected Z=0 at spawn flat x={x}, got {z}"
        assert dz == 0.0, f"Expected dZ=0 at spawn flat x={x}, got {dz}"
        assert y == 0.0, f"Expected Y=0 at spawn flat x={x}, got {y}"


def test_road_curve_mountain_smoothness():
    seed = 1170.0
    for x in [100.0, 250.0, 500.0, 1500.0]:
        z, dz = get_procedural_road_curve(x, seed)
        y = get_procedural_road_elevation(x, seed)
        assert math.isfinite(z)
        assert math.isfinite(dz)
        assert math.isfinite(y)


def test_distance_to_centerline():
    seed = 1170.0
    # On the centerline at spawn
    dist, t = get_distance_to_centerline(0.0, 0.0, seed)
    assert dist < 1e-3
    assert abs(t) < 1e-3

    # Off-centerline
    dist_off, _ = get_distance_to_centerline(100.0, 50.0, seed)
    assert dist_off > 0.0
    assert math.isfinite(dist_off)


def test_raycast_distance_bounds():
    seed = 1170.0
    dist = compute_ray_distance_to_road_edge(
        pos_x=0.0, pos_z=0.0, ray_heading=math.pi / 2, seed=seed, road_half_width=16.0, max_dist=60.0
    )
    # Perpendicular ray at origin with road along X should hit edge at ~16m
    assert 14.0 <= dist <= 18.0
