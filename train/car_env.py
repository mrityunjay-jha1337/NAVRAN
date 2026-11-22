"""
High-Speed Autonomous Car Driving Gymnasium Environment.
Implements the 30-D Observation Space, 3-Channel Continuous Control,
Vehicle Dynamics, Domain Randomization, and Multi-Objective Potential-Based Reward.
"""

import math
import os
import sys
from typing import Any, Dict, Optional, Tuple

# Ensure train directory is in path
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

try:
    import numpy as np
except ImportError:
    np = None

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    class gym:
        class Env:
            pass
    class spaces:
        class Box:
            def __init__(self, low, high, shape, dtype=None):
                self.low = low
                self.high = high
                self.shape = shape
                self.dtype = dtype
            def sample(self):
                if np is not None:
                    return np.random.uniform(self.low, self.high, size=self.shape).astype(self.dtype)
                return [0.0] * self.shape[0]

from config import ROAD_CONFIG, VEHICLE_CONFIG, REWARD_CONFIG, MODEL_CONFIG
from road_math import (
    get_procedural_road_curve,
    get_procedural_road_elevation,
    compute_ray_distance_to_road_edge,
    get_distance_to_centerline,
)
from target_manager import TargetManager


def _clip(val: float, low: float, high: float) -> float:
    """Clips scalar val between low and high without requiring numpy."""
    return max(low, min(high, val))


class CarDashEnv(gym.Env):
    """
    Gymnasium environment for goal-conditioned autonomous highway navigation.
    
    Actions (3 Continuous Channels in [-1.0, 1.0]):
      - a[0]: Steering (-1.0 = Full Right, +1.0 = Full Left)
      - a[1]: Throttle / Brake (>0 = Acceleration, <0 = Active Braking)
      - a[2]: Shift Nitro Boost (>0.20 triggers nitro acceleration in Stage 2)
      
    Observations (30 Continuous Features in [-1.0, 1.0]):
      - 0..8:   9 Synthetic LiDAR raycasts
      - 9..12:  4 Centerline lateral offsets [5m, 15m, 30m, 55m]
      - 13..16: 4 Road tangent heading deviations
      - 17:     Forward speed (normalized to 45 m/s)
      - 18:     Lateral slip speed (normalized to 15 m/s)
      - 19:     Yaw rate (normalized to 3.0 rad/s)
      - 20:     Current steer angle (normalized to 0.40 rad)
      - 21..23: 3 Road vertical elevation slopes [5m, 15m, 35m]
      - 24:     Framerate delta (0.0 in fixed-step headless simulation)
      - 25:     Normalized target Euclidean distance [0.0, 1.0]
      - 26:     Target forward offset in car frame [-1.0, 1.0]
      - 27:     Target lateral offset in car frame [-1.0, 1.0]
      - 28:     Target heading angle error [-1.0, 1.0]
      - 29:     Airborne state indicator (0.0 = Grounded, 1.0 = Airborne)
    """

    metadata = {"render_modes": []}

    def __init__(self, curriculum_stage: int = 2):
        super().__init__()
        self.curriculum_stage = curriculum_stage
        self.target_mgr = TargetManager(
            road_width=ROAD_CONFIG.ROAD_WIDTH,
            max_lookahead_dist=ROAD_CONFIG.MAX_LOOKAHEAD_DIST
        )

        # 30-Dimensional Observation Vector bounded to [-1.0, 1.0]
        dtype = np.float32 if np is not None else None
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(MODEL_CONFIG.OBS_DIM,), dtype=dtype
        )
        # 3 Continuous Action Channels bounded to [-1.0, 1.0]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(MODEL_CONFIG.ACTION_DIM,), dtype=dtype
        )

        # Physical constants
        self.MASS = VEHICLE_CONFIG.MASS
        self.DT = VEHICLE_CONFIG.PHYSICS_DT

        # Domain randomization parameters (reset per episode)
        self.mass = self.MASS
        self.steer_response = VEHICLE_CONFIG.STEER_RESPONSE_RATE
        self.grip_damping = VEHICLE_CONFIG.LATERAL_GRIP_DAMPING

        # State variables
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.pos_z = 0.0
        self.yaw = 0.0
        self.vx = 0.0
        self.vz = 0.0
        self.vy = 0.0
        self.yaw_rate = 0.0
        self.steer_angle = 0.0
        self.prev_steer = 0.0
        self.prev_throttle = 0.0
        self.step_count = 0
        self.is_airborne = False
        self.airborne_steps = 0
        self.standstill_steps = 0
        self.prev_x = 0.0
        self.prev_z = 0.0
        self.seed_val = ROAD_CONFIG.DEFAULT_SEED
        self.target_x = 0.0
        self.target_y = 0.0
        self.target_z = 0.0
        self.prev_target_dist = 0.0
        self.prev_x = 0.0
        self.prev_z = 0.0

    def set_stage(self, stage: int):
        """Allows dynamic curriculum progression."""
        self.curriculum_stage = stage

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Resets the environment state, procedural seed, and target waypoint with domain randomization."""
        import random
        if seed is not None:
            random.seed(seed)
            if np is not None:
                np.random.seed(seed)

        if options and "road_seed" in options:
            self.seed_val = float(options["road_seed"])
        elif seed is not None and seed > 1000:
            self.seed_val = float(seed)
        elif seed is not None:
            self.seed_val = ROAD_CONFIG.DEFAULT_SEED if (seed % 2 == 0) else float(seed + 1000)
        else:
            # 35% default seed (steep 52% hill & chicane), 65% diverse procedural highway seeds
            self.seed_val = ROAD_CONFIG.DEFAULT_SEED if (random.random() < 0.35) else float(random.randint(1000, 99999))

        # Domain Randomization: mass +/- 15%, steer response +/- 15%, tire grip +/- 15%
        if np is not None:
            self.mass = float(self.MASS * np.random.uniform(0.85, 1.15))
            self.steer_response = float(VEHICLE_CONFIG.STEER_RESPONSE_RATE * np.random.uniform(0.85, 1.15))
            self.grip_damping = float(VEHICLE_CONFIG.LATERAL_GRIP_DAMPING * np.random.uniform(0.85, 1.15))
        else:
            self.mass = self.MASS * random.uniform(0.85, 1.15)
            self.steer_response = VEHICLE_CONFIG.STEER_RESPONSE_RATE * random.uniform(0.85, 1.15)
            self.grip_damping = VEHICLE_CONFIG.LATERAL_GRIP_DAMPING * random.uniform(0.85, 1.15)

        self.pos_x = 0.0
        self.pos_y = 0.0
        self.pos_z = 0.0
        self.yaw = 0.0
        self.vx = 0.0
        self.vz = 0.0
        self.vy = 0.0
        self.yaw_rate = 0.0
        self.steer_angle = 0.0
        self.prev_steer = 0.0
        self.prev_throttle = 0.0
        self.step_count = 0
        self.is_airborne = False
        self.airborne_steps = 0
        self.standstill_steps = 0
        self.prev_x = 0.0
        self.prev_z = 0.0

        # Spawn valid forward target on road surface
        self.target_x, self.target_y, self.target_z = self.target_mgr.sample_forward_target(
            self.pos_x, self.seed_val
        )
        _, _, _, _, self.prev_target_dist = self.target_mgr.compute_normalized_target_features(
            self.pos_x, self.pos_y, self.pos_z, self.yaw,
            self.target_x, self.target_y, self.target_z
        )

        return self._get_obs(), {}

    def _get_obs(self) -> Any:
        """Constructs the complete 30-dimensional observation vector."""
        if np is not None:
            obs = np.zeros(MODEL_CONFIG.OBS_DIM, dtype=np.float32)
        else:
            obs = [0.0] * MODEL_CONFIG.OBS_DIM

        # 1. 9 Synthetic LiDAR boundary rays [-75 deg to +75 deg]
        for i, angle_offset in enumerate(ROAD_CONFIG.RAY_ANGLES_RAD):
            ray_heading = self.yaw + angle_offset
            dist = compute_ray_distance_to_road_edge(
                self.pos_x, self.pos_z, ray_heading, self.seed_val,
                road_half_width=ROAD_CONFIG.HALF_WIDTH,
                max_dist=ROAD_CONFIG.LIDAR_MAX_DIST
            )
            obs[i] = dist / ROAD_CONFIG.LIDAR_MAX_DIST

        # 2. 4 Centerline lateral offsets & road tangents
        forward_x = math.cos(self.yaw)
        for i, d in enumerate(ROAD_CONFIG.CENTERLINE_LOOKAHEADS):
            look_x = self.pos_x + forward_x * d
            road_z, road_dz = get_procedural_road_curve(look_x, self.seed_val)
            obs[9 + i] = _clip((road_z - self.pos_z) / ROAD_CONFIG.HALF_WIDTH, -1.0, 1.0)
            road_tangent_angle = math.atan2(road_dz, 1.0)
            obs[13 + i] = _clip(road_tangent_angle - self.yaw, -1.0, 1.0)

        # 3. Vehicle Telemetry
        obs[17] = _clip(self.vx / 45.0, -1.0, 1.0)
        obs[18] = _clip(self.vz / 15.0, -1.0, 1.0)
        obs[19] = _clip(self.yaw_rate / 3.0, -1.0, 1.0)
        obs[20] = _clip(self.steer_angle / VEHICLE_CONFIG.MAX_STEER_ANGLE, -1.0, 1.0)

        # 4. Elevation Slopes & clean feature 24
        obs[21] = (get_procedural_road_elevation(self.pos_x + 5.0, self.seed_val) - self.pos_y) / 5.0
        obs[22] = (get_procedural_road_elevation(self.pos_x + 15.0, self.seed_val) - self.pos_y) / 15.0
        obs[23] = (get_procedural_road_elevation(self.pos_x + 35.0, self.seed_val) - self.pos_y) / 35.0
        obs[24] = 0.0  # Framerate jitter is 0.0 in fixed-step headless simulation

        # 5. Normalized Target Features
        norm_dist, norm_dx, norm_dz, norm_h_err, _ = self.target_mgr.compute_normalized_target_features(
            self.pos_x, self.pos_y, self.pos_z, self.yaw,
            self.target_x, self.target_y, self.target_z
        )
        obs[25] = norm_dist
        obs[26] = norm_dx
        obs[27] = norm_dz
        obs[28] = norm_h_err

        # 6. Airborne state indicator (0.0 = Grounded, 1.0 = Airborne)
        obs[29] = 1.0 if self.is_airborne else 0.0

        return obs

    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """Simulates one step of vehicle physics and returns RL transition tuple."""
        self.step_count += 1

        steer_in = float(_clip(action[0], -1.0, 1.0))
        throttle_in = float(_clip(action[1], -1.0, 1.0))
        shift_in = float(action[2]) > VEHICLE_CONFIG.SHIFT_THRESHOLD and (self.curriculum_stage >= 2)

        # 1. Steering Actuation with dynamic response rate
        target_steer = steer_in * VEHICLE_CONFIG.MAX_STEER_ANGLE
        self.steer_angle += (target_steer - self.steer_angle) * self.steer_response * self.DT

        # 1b. Road vertical elevation slope calculation (matching Three.js forward.y)
        y_curr = get_procedural_road_elevation(self.pos_x, self.seed_val)
        y_next = get_procedural_road_elevation(self.pos_x + 1.0, self.seed_val)
        slope_tan = y_next - y_curr
        slope_sin = math.sin(math.atan2(slope_tan, 1.0))

        # Incline gravitational deceleration (Pure real physics, no hardcoded artificial assists)
        incline_gravity = -20.0 * slope_sin

        # 2. Longitudinal Acceleration & Nitro Boost with Real Damping & Aerodynamic Drag
        is_boosting = shift_in and (throttle_in > 0.0)

        # Real-world physics: Rapier linear damping (0.08 matching Rapier3D) + Aerodynamic drag
        drag_decel = (0.08 * self.vx) + (0.00035 * self.vx * self.vx)

        if throttle_in > 0.0:
            force = VEHICLE_CONFIG.BOOST_ACCEL_FORCE if is_boosting else VEHICLE_CONFIG.NORMAL_ACCEL_FORCE
            speed_cap = VEHICLE_CONFIG.BOOST_MAX_SPEED if is_boosting else VEHICLE_CONFIG.NORMAL_MAX_SPEED
            engine_accel = force * throttle_in / self.mass
            net_accel = engine_accel + incline_gravity - drag_decel
            self.vx = max(0.0, min(speed_cap, self.vx + net_accel * self.DT))
        elif throttle_in < 0.0:
            # Brake decelerates high speed down to safe cornering floor (8 m/s ~ 29 km/h)
            brake_force = VEHICLE_CONFIG.BRAKE_FORCE * abs(throttle_in)
            brake_decel = (brake_force / self.mass) + drag_decel
            self.vx = max(0.0, self.vx - brake_decel * self.DT)
        else:
            # Gentle coasting drag matching COAST_DECEL in three.jsx
            coast_decel = max(1.0, drag_decel)
            self.vx = max(0.0, self.vx - coast_decel * self.DT)

        # Forward velocity floor at 0.0 m/s (strictly eliminates backwards reversing)
        self.vx = max(self.vx, 0.0)

        # 3. Dynamic Yaw Kinematics with high-speed stability clamping (Matches three.jsx)
        speed_ratio = max(0.0, min(1.0, (self.vx - 20.0) / 70.0))
        max_yaw_rate = 3.2 * (1.0 - speed_ratio) + 1.3 * speed_ratio
        kinematic_yaw = (self.vx / VEHICLE_CONFIG.WHEELBASE) * math.tan(self.steer_angle)
        target_yaw_rate = _clip(kinematic_yaw, -max_yaw_rate, max_yaw_rate)
        self.yaw_rate += (target_yaw_rate - self.yaw_rate) * min(1.0, 12.0 * self.DT)
        self.yaw += self.yaw_rate * self.DT

        # 4. Rotating body-frame lateral velocity dynamics (Matches Rapier rigid body + tire grip impulse in three.jsx)
        # Kinematic lateral acceleration in rotating body frame: -yaw_rate * vx
        lat_accel_kinematic = -self.yaw_rate * self.vx
        # Tire lateral grip opposes vz with damping up to MAX_TIRE_LAT_ACCEL
        max_lat = VEHICLE_CONFIG.MAX_TIRE_LAT_ACCEL
        tire_lat_accel = -_clip(self.vz * self.grip_damping * 10.0, -max_lat, max_lat)
        self.vz += (lat_accel_kinematic + tire_lat_accel) * self.DT
        # Lateral grip friction damping
        self.vz *= (1.0 - min(0.85, self.grip_damping * self.DT * 10.0))

        # 5. Position Integration (Record previous position for swept-segment collision)
        self.prev_x = self.pos_x
        self.prev_z = self.pos_z
        cos_y = math.cos(self.yaw)
        sin_y = math.sin(self.yaw)
        self.pos_x += (self.vx * cos_y - self.vz * sin_y) * self.DT
        self.pos_z += (self.vx * sin_y + self.vz * cos_y) * self.DT

        # 6. Elevation & Suspension Airborne Dynamics (Matching Rapier gravity 20.0 m/s^2 & 0.9m threshold)
        road_surface_y = get_procedural_road_elevation(self.pos_x, self.seed_val)
        elevation_delta = self.pos_y - road_surface_y
        if elevation_delta > 0.9:
            self.is_airborne = True
            self.vy -= 20.0 * self.DT  # Matches Rapier gravity in three.jsx
            self.pos_y += self.vy * self.DT
        else:
            self.is_airborne = False
            # Suspension tracks road surface smoothly
            self.pos_y = road_surface_y
            self.vy = 0.0

        # 7. Distance to Centerline (Exact Orthogonal Euclidean Distance)
        d_center, _ = get_distance_to_centerline(self.pos_x, self.pos_z, self.seed_val)

        # 8. Target Distance & Navigation Update
        norm_dist, norm_local_dx, norm_local_dz, norm_h_err, curr_target_dist = self.target_mgr.compute_normalized_target_features(
            self.pos_x, self.pos_y, self.pos_z, self.yaw,
            self.target_x, self.target_y, self.target_z
        )

        # -------------------------------------------------------------
        # Potential-Based & Progress-Driven Reward Calculation
        # (Zero Stationary Survival Bonus Trap - Rewards only forward motion & targets)
        # -------------------------------------------------------------
        road_z, road_dz = get_procedural_road_curve(self.pos_x, self.seed_val)
        road_tangent = math.atan2(road_dz, 1.0)
        heading_alignment = math.cos(self.yaw - road_tangent)
        progress_mult = 0.0 if self.is_airborne else 1.0

        # Multi-horizon road curvature lookahead for cornering speed safety & boost gating
        forward_x = math.cos(self.yaw)
        look_25_x = self.pos_x + forward_x * 25.0
        look_50_x = self.pos_x + forward_x * 50.0
        look_80_x = self.pos_x + forward_x * 80.0
        _, dz_25 = get_procedural_road_curve(look_25_x, self.seed_val)
        _, dz_50 = get_procedural_road_curve(look_50_x, self.seed_val)
        _, dz_80 = get_procedural_road_curve(look_80_x, self.seed_val)
        tangent_25 = math.atan2(dz_25, 1.0)
        tangent_50 = math.atan2(dz_50, 1.0)
        tangent_80 = math.atan2(dz_80, 1.0)

        curve_ahead_25 = abs(tangent_25 - self.yaw)
        curve_ahead_50 = abs(tangent_50 - self.yaw)
        curve_ahead_80 = abs(tangent_80 - self.yaw)

        delta_tangent_25 = abs(tangent_25 - road_tangent)
        delta_tangent_50 = abs(tangent_50 - road_tangent)
        delta_tangent_80 = abs(tangent_80 - road_tangent)

        upcoming_sharp_curve = (
            (curve_ahead_25 > 0.28)
            or (curve_ahead_50 > 0.38)
            or (curve_ahead_80 > 0.50)
            or (delta_tangent_25 > 0.22)
            or (delta_tangent_50 > 0.35)
            or (delta_tangent_80 > 0.48)
        )

        # A. Forward Velocity & Road Corridor Progress
        # Scaled by forward speed (m/s) and heading alignment with road
        norm_speed = max(0.0, min(2.0, self.vx / 35.0))
        r_fwd_prog = REWARD_CONFIG.FORWARD_PROGRESS_WEIGHT * norm_speed * max(0.0, heading_alignment) * progress_mult

        # A1. Cruising Speed Reward (Normalizer: 45 m/s ~ 162 km/h)
        speed_ratio = max(0.0, min(1.0, self.vx / REWARD_CONFIG.SPEED_NORMALIZER))
        r_speed = REWARD_CONFIG.SPEED_WEIGHT * speed_ratio * progress_mult

        # A2. Clean Tarmac Progression Reward (Scaled with forward velocity on road)
        r_stay = 0.0
        if (d_center <= ROAD_CONFIG.HALF_WIDTH) and (not self.is_airborne):
            r_stay = REWARD_CONFIG.ROAD_STAY_REWARD * min(1.5, max(0.0, self.vx / 35.0))

        # A3. Incline Hill-Climb Reward: rewards maintaining momentum up mountain slopes
        r_hill = 0.0
        if slope_sin > 0.02 and (not self.is_airborne):
            r_hill = 3.0 * slope_sin * min(1.0, max(0.0, self.vx / 20.0))

        # A4. Dynamic Throttle & Curve Braking Reward:
        # On straightaways & open roads: rewards positive accelerator depression.
        # When approaching/negotiating a sharp curve at high speed (>25 m/s ~ 90 km/h): rewards active braking!
        if upcoming_sharp_curve and self.vx > 25.0:
            overspeed = min(2.0, (self.vx - 25.0) / 8.0)
            if throttle_in < 0.0:
                r_throttle = 4.0 * abs(throttle_in) * overspeed * progress_mult
            else:
                r_throttle = -4.0 * throttle_in * overspeed * progress_mult
        else:
            r_throttle = 1.0 * max(0.0, throttle_in) * progress_mult

        centrifugal_accel = abs(self.vx * self.yaw_rate)

        # B. Highway Edge Repulsion & Centering Gradient:
        # If car drifts past 6.0m from centerline (half-width = 16m), reward steering back toward center
        r_corridor_return = 0.0
        if d_center > 6.0:
            center_z, _ = get_procedural_road_curve(self.pos_x, self.seed_val)
            dz_to_center = center_z - self.pos_z
            alignment_with_center = steer_in * math.copysign(1.0, dz_to_center)
            r_corridor_return = 3.5 * _clip(alignment_with_center, -1.0, 1.0) * min(2.0, (d_center - 6.0) / 5.0)

        # C. Target Distance Progress Potential: (prev_dist - curr_dist)
        dist_delta = self.prev_target_dist - curr_target_dist
        local_dz = norm_local_dz * ROAD_CONFIG.HALF_WIDTH
        lat_target_err = abs(local_dz)
        r_target_progress = _clip(dist_delta * 4.0, -4.0, 4.0)

        # D. Direct Target Heading Steering Guidance & Facing Alignment:
        # target_angle: angle to target in vehicle frame.
        # target_angle > 0 means target is to the left (+Z), steer_in should be > 0.
        # target_angle < 0 means target is to the right (-Z), steer_in should be < 0.
        target_angle = math.atan2(local_dz, max(1.0, norm_local_dx * self.target_mgr.max_lookahead_dist))
        target_steer_dir = _clip(target_angle / 0.35, -1.0, 1.0)
        target_steer_alignment = steer_in * target_steer_dir
        r_target_steer = 6.0 * target_steer_alignment * min(1.0, max(0.3, self.vx / 15.0)) * progress_mult

        cos_to_target = math.cos(target_angle)
        r_target_facing = 2.0 * max(0.0, cos_to_target) * min(1.0, max(0.3, self.vx / 15.0)) * progress_mult

        # D3. Urgent Proximity Interception Guidance (Within 40m)
        r_target_proximity = 0.0
        if curr_target_dist < 40.0:
            if lat_target_err <= 3.5:
                # Car is on line to physically hit the beacon cylinder/ring (radius <= 3.5m)
                r_target_proximity = 8.0 * (1.0 - (lat_target_err / 3.5)) * progress_mult
            else:
                # Car is missing target laterally
                r_target_proximity = -6.0 * min(2.0, (lat_target_err - 3.5) / 3.5) * progress_mult

        # E. PHYSICAL Checkpoint Coordinate Touch:
        # Swept collision detection to eliminate tunneling at high speeds
        dx_step = self.pos_x - self.prev_x
        dz_step = self.pos_z - self.prev_z
        seg_len_sq = dx_step * dx_step + dz_step * dz_step
        if seg_len_sq > 1e-6:
            u = ((self.target_x - self.prev_x) * dx_step + (self.target_z - self.prev_z) * dz_step) / seg_len_sq
            u = max(0.0, min(1.0, u))
            closest_x = self.prev_x + u * dx_step
            closest_z = self.prev_z + u * dz_step
            swept_dist = math.hypot(self.target_x - closest_x, self.target_z - closest_z)
        else:
            swept_dist = curr_target_dist

        r_reach = 0.0
        is_physical_touch = (swept_dist <= REWARD_CONFIG.TARGET_ARRIVAL_RADIUS or curr_target_dist <= REWARD_CONFIG.TARGET_ARRIVAL_RADIUS) and (not self.is_airborne)

        if is_physical_touch:
            r_reach = REWARD_CONFIG.TARGET_ARRIVAL_BONUS
            self.target_x, self.target_y, self.target_z = self.target_mgr.sample_forward_target(
                self.pos_x, self.seed_val
            )
            _, _, norm_local_dz, norm_h_err, curr_target_dist = self.target_mgr.compute_normalized_target_features(
                self.pos_x, self.pos_y, self.pos_z, self.yaw,
                self.target_x, self.target_y, self.target_z
            )
        elif (self.pos_x > self.target_x + 1.0) and not is_physical_touch:
            # Target missed! Passed to the side without touching!
            r_reach = REWARD_CONFIG.TARGET_MISS_PENALTY
            self.target_x, self.target_y, self.target_z = self.target_mgr.sample_forward_target(
                self.pos_x, self.seed_val
            )
            _, _, norm_local_dz, norm_h_err, curr_target_dist = self.target_mgr.compute_normalized_target_features(
                self.pos_x, self.pos_y, self.pos_z, self.yaw,
                self.target_x, self.target_y, self.target_z
            )

        # F. Progressive Road Corridor Departure Penalty (Quadratic barrier starting at 6.5m)
        r_corridor_penalty = 0.0
        if d_center > 6.5:
            r_corridor_penalty = -0.15 * ((d_center - 6.5) ** 2.0)

        # G. Off-Road Penalty (Outside 16m tarmac)
        r_off_road = 0.0
        if d_center > ROAD_CONFIG.HALF_WIDTH:
            r_off_road = REWARD_CONFIG.OFF_ROAD_BASE_PENALTY + REWARD_CONFIG.OFF_ROAD_PENALTY_SCALE * (d_center - ROAD_CONFIG.HALF_WIDTH)

        # H. Centrifugal Lateral Acceleration / Tire Overload Penalty
        centrifugal_accel = abs(self.vx * self.yaw_rate)
        r_lat_overload = 0.0
        if centrifugal_accel > 10.5:
            r_lat_overload = -1.0 * (centrifugal_accel - 10.5)

        # I. Standstill & Low Speed Penalty
        r_standstill = REWARD_CONFIG.STANDSTILL_PENALTY * max(0.0, 1.0 - self.vx / 20.0) if self.vx < 20.0 else 0.0
        r_reverse = 0.0

        # J. Anti-Spin Penalty
        road_heading_error = math.acos(_clip(heading_alignment, -1.0, 1.0))
        r_spin = -4.0 * (road_heading_error / math.pi) if road_heading_error > 0.8 else 0.0

        # K. Airborne Penalty
        r_airborne = REWARD_CONFIG.AIRBORNE_PENALTY if self.is_airborne else 0.0

        # L. Direct Tactical Nitro Boost Reward & Policy Gradient:
        # Actively rewards boosting when on safe straightaway road corridor,
        # and penalizes boosting in curves, near road edges, or when steering to hit an offset target.
        r_boost = 0.0
        if self.curriculum_stage >= 2 and self.vx > 15.0 and (not self.is_airborne):
            is_target_near_and_offset = (curr_target_dist < 40.0) and (lat_target_err > 2.0)

            is_safe_straightaway = (
                (d_center < 6.0)
                and (heading_alignment > 0.88)
                and (abs(self.steer_angle) < 0.12)
                and (centrifugal_accel < 8.0)
                and (self.vx > 18.0)
                and (not is_target_near_and_offset)
                and (not upcoming_sharp_curve)
            )
            is_curve_or_turning = (
                (d_center > 7.5)
                or (heading_alignment < 0.82)
                or (abs(self.steer_angle) > 0.14)
                or (centrifugal_accel > 10.5)
                or is_target_near_and_offset
                or upcoming_sharp_curve
            )
            boost_val = float(_clip(action[2], -1.0, 1.0))
            if is_safe_straightaway:
                if boost_val > 0.0:
                    r_boost = 18.0 * boost_val * min(1.5, max(0.8, self.vx / 30.0))
                else:
                    r_boost = -8.0 * (1.0 - boost_val)
            elif is_curve_or_turning:
                if boost_val > 0.0:
                    r_boost = -16.0 * boost_val
                else:
                    r_boost = 0.0
            else:
                if boost_val > 0.0:
                    r_boost = -4.0 * boost_val
                else:
                    r_boost = 0.0

        # M. Action Smoothness Penalty (Eliminates Jitter)
        r_jerk = (
            REWARD_CONFIG.STEER_JERK_PENALTY * (steer_in - self.prev_steer) ** 2
            + REWARD_CONFIG.THROTTLE_JERK_PENALTY * (throttle_in - self.prev_throttle) ** 2
        )

        step_reward = float(
            r_fwd_prog
            + r_speed
            + r_stay
            + r_hill
            + r_throttle
            + r_corridor_return
            + r_target_progress
            + r_target_steer
            + r_target_facing
            + r_target_proximity
            + r_reach
            + r_corridor_penalty
            + r_off_road
            + r_lat_overload
            + r_standstill
            + r_reverse
            + r_spin
            + r_airborne
            + r_boost
            - r_jerk
        )

        # Termination & Truncation
        terminated = False
        truncated = self.step_count >= 2000

        # 1. Off-road severe crash termination
        if d_center > ROAD_CONFIG.CRASH_BOUNDARY_OFFSET:
            terminated = True
            step_reward = REWARD_CONFIG.CRASH_PENALTY

        # 2. Fatal backward spinout termination (facing backwards > 115 degrees)
        if road_heading_error > 2.0:
            terminated = True
            step_reward = REWARD_CONFIG.CRASH_PENALTY

        # 3. Airborne jumping termination: prolonged flight (> 20 steps / 0.33s)
        if self.is_airborne:
            self.airborne_steps += 1
            if self.airborne_steps > 20:
                terminated = True
                step_reward = REWARD_CONFIG.AIRBORNE_CRASH_PENALTY
        else:
            self.airborne_steps = 0

        # 4. Motionless standstill termination: if car is stationary for > 120 steps after spawn
        if self.vx < 1.0 and self.step_count > 60:
            self.standstill_steps += 1
            if self.standstill_steps > 120:
                terminated = True
                step_reward = REWARD_CONFIG.STANDSTILL_PENALTY * 5.0
        else:
            self.standstill_steps = 0

        # Update previous state cache
        self.prev_steer = steer_in
        self.prev_throttle = throttle_in
        self.prev_target_dist = curr_target_dist

        info = {
            "speed_kmh": self.vx * 3.6,
            "d_center": d_center,
            "is_airborne": self.is_airborne,
            "is_boosting": is_boosting,
            "target_dist": curr_target_dist,
            "target_touch": is_physical_touch,
        }

        return self._get_obs(), step_reward, terminated, truncated, info
