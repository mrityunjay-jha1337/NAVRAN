import math
import pytest
import os
import sys

_TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TRAIN_DIR not in sys.path:
    sys.path.insert(0, _TRAIN_DIR)

from target_manager import TargetManager
from road_math import get_distance_to_centerline


def test_target_manager_on_road_projection():
    mgr = TargetManager(road_width=32.0)
    seed = 1170.0

    proj_x, proj_y, proj_z = mgr.project_to_nearest_road_point(20.0, 0.0, seed)
    assert abs(proj_x - 20.0) < 0.1
    assert abs(proj_z - 0.0) < 0.1
    assert abs(proj_y - 0.0) < 0.1


def test_target_manager_off_road_clamping():
    mgr = TargetManager(road_width=32.0)
    seed = 1170.0

    # Wildly off-road point (lateral +150m)
    proj_x, proj_y, proj_z = mgr.project_to_nearest_road_point(200.0, 150.0, seed)
    dist_to_center, _ = get_distance_to_centerline(proj_x, proj_z, seed)

    # Clamped within drivable corridor (half_width * 0.75 = 12.0m)
    assert dist_to_center <= mgr.half_width + 0.5
    assert math.isfinite(proj_y)


def test_sample_forward_target():
    mgr = TargetManager(road_width=32.0)
    seed = 1170.0
    car_x = 100.0

    target_x, target_y, target_z = mgr.sample_forward_target(car_x, seed, min_dist=50.0, max_dist=130.0)
    assert target_x > car_x
    assert 50.0 <= (target_x - car_x) <= 130.0
    assert math.isfinite(target_y)
    assert math.isfinite(target_z)


def test_compute_normalized_target_features():
    mgr = TargetManager(road_width=32.0, max_lookahead_dist=300.0)

    norm_dist, norm_dx, norm_dz, norm_h_err, dist = mgr.compute_normalized_target_features(
        car_x=0.0, car_y=0.0, car_z=0.0, car_yaw=0.0,
        target_x=150.0, target_y=5.0, target_z=10.0
    )

    assert 0.0 <= norm_dist <= 1.0
    assert -1.0 <= norm_dx <= 1.0
    assert -1.0 <= norm_dz <= 1.0
    assert -1.0 <= norm_h_err <= 1.0
    assert dist > 0.0
