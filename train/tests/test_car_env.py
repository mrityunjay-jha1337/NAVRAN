import math
import numpy as np
import pytest
import os
import sys

_TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TRAIN_DIR not in sys.path:
    sys.path.insert(0, _TRAIN_DIR)

from car_env import CarDashEnv


def test_env_initialization_and_reset():
    env = CarDashEnv()
    obs, info = env.reset(seed=42)

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (30,)
    assert obs.dtype == np.float32

    # All observation components bounded in [-1.0, 1.0]
    assert np.all(obs >= -1.0)
    assert np.all(obs <= 1.0)
    # Feature 24 should be 0.0 (clean headless observation)
    assert obs[24] == 0.0


def test_env_step_contract():
    env = CarDashEnv()
    env.reset(seed=42)

    action = np.array([0.0, 1.0, 0.0], dtype=np.float32)  # Full throttle forward
    obs, reward, terminated, truncated, info = env.step(action)

    assert obs.shape == (30,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)
    assert "speed_kmh" in info
    assert "d_center" in info


def test_no_stationary_survival_trap():
    """Verify car sitting idle at spawn does NOT collect positive survival bonus."""
    env = CarDashEnv()
    env.reset(seed=42)

    # Idle action (no throttle, no steer)
    action = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)

    # Stationary reward must be <= 0 (penalizing or zero, not positive +19 exploitation)
    assert reward <= 0.0, f"Expected non-positive reward for stationary car, got {reward}"


def test_env_episode_rollout():
    env = CarDashEnv()
    env.reset(seed=123)

    for _ in range(100):
        action = np.array([0.05, 0.8, -1.0], dtype=np.float32)
        obs, reward, terminated, truncated, _ = env.step(action)
        assert np.all(np.isfinite(obs))
        assert math.isfinite(reward)
        if terminated or truncated:
            break


def test_corridor_penalty_gradient():
    """Verify that drifting near road edge (e.g. 13m off) is penalized relative to driving near centerline."""
    env1 = CarDashEnv()
    env1.reset(seed=42)
    for _ in range(30):
        env1.step(np.array([0.0, 1.0, -1.0], dtype=np.float32))

    env1.pos_z = 0.0
    env1.target_x = env1.pos_x + 50.0
    env1.target_z = 0.0
    env1.prev_target_dist = 50.0
    _, center_reward, _, _, _ = env1.step(np.array([0.0, 0.5, -1.0], dtype=np.float32))

    env2 = CarDashEnv()
    env2.reset(seed=42)
    for _ in range(30):
        env2.step(np.array([0.0, 1.0, -1.0], dtype=np.float32))

    env2.pos_z = 13.0  # 13m off center (near edge)
    env2.target_x = env2.pos_x + 50.0
    env2.target_z = 0.0
    env2.prev_target_dist = math.hypot(50.0, 13.0)
    _, off_reward, _, _, _ = env2.step(np.array([0.0, 0.5, -1.0], dtype=np.float32))

    assert off_reward < center_reward, f"Expected off-center reward ({off_reward}) < center reward ({center_reward})"


def test_body_frame_lateral_kinematics():
    """Verify that steering left (+steer) at speed produces negative body lateral velocity (centrifugal drift)."""
    env = CarDashEnv()
    env.reset(seed=42)
    env.vx = 40.0
    env.vz = 0.0

    action = np.array([0.5, 0.5, -1.0], dtype=np.float32)
    env.step(action)

    assert env.steer_angle > 0.0
    assert env.yaw_rate > 0.0
    # Kinematic lateral acceleration in rotating body frame is -yaw_rate * vx < 0
    assert env.vz < 0.0, f"Expected negative body-frame lateral velocity under left turn, got {env.vz}"


def test_checkpoint_physical_touch():
    """Verify that reaching target waypoint coordinates triggers TARGET_ARRIVAL_BONUS."""
    from config import REWARD_CONFIG
    env = CarDashEnv()
    env.reset(seed=42)
    env.pos_x = env.target_x
    env.pos_y = env.target_y
    env.pos_z = env.target_z
    env.vx = 20.0

    action = np.array([0.0, 0.5, -1.0], dtype=np.float32)
    _, reward, _, _, _ = env.step(action)

    assert reward >= REWARD_CONFIG.TARGET_ARRIVAL_BONUS, f"Expected checkpoint arrival bonus >= {REWARD_CONFIG.TARGET_ARRIVAL_BONUS}, got {reward}"


def test_steep_hill_climb_no_stall():
    """Verify car climbs steep 52% / 25.4 degree mountain hill without getting stuck or reversing when throttle is applied."""
    env = CarDashEnv()
    env.reset(options={"road_seed": 1170.0})

    # Position vehicle on steep incline at x=55m
    env.pos_x = 55.0
    env.vx = 15.0
    initial_vx = env.vx

    # Apply forward throttle
    action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for _ in range(15):
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    # Verify car accelerates forward and does not stall (vx increases and pos_x progresses)
    assert env.vx > initial_vx, f"Expected car to accelerate up hill, but vx changed from {initial_vx} to {env.vx}"
    assert env.pos_x > 55.0, f"Expected forward progress, got {env.pos_x}"
    assert env.vx > 15.0, f"Expected maintaining speed above 15 m/s, got {env.vx}"


def test_no_side_passing_cheat():
    """Verify that passing 4.5m to the side of the target is NOT counted as a physical touch, and results in a miss penalty."""
    from config import REWARD_CONFIG
    env = CarDashEnv()
    env.reset(seed=42)

    # Set car ahead approaching target, but 4.5m to the side laterally
    env.target_x = 100.0
    env.target_z = 0.0
    env.pos_x = 98.0
    env.pos_z = 4.5  # 4.5m away (outside 2.5m physical touch radius)
    env.vx = 25.0

    action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    _, reward, _, _, _ = env.step(action)

    # Must NOT count as hit!
    assert reward < REWARD_CONFIG.TARGET_ARRIVAL_BONUS, f"Side passing should NOT collect target arrival bonus, got reward {reward}"

    # Now drive past the target along +X
    env.pos_x = 103.0
    env.pos_z = 4.5
    _, miss_reward, _, _, _ = env.step(action)

    # Must receive miss penalty
    assert miss_reward <= 0.0, f"Passing target without touching must be penalized, got {miss_reward}"


