"""
Configuration and Hyperparameter Specification for Autonomous Car Driving RL Agent.
Hardware Target: NVIDIA GeForce RTX 2050 (4 GB GDDR6) + 16 GB System RAM.
Matches Three.js & Rapier3D physics in browser environment.
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import os


@dataclass(frozen=True)
class RoadConfig:
    """Analytical Road Geometry Constants."""
    ROAD_WIDTH: float = 32.0
    HALF_WIDTH: float = 16.0
    CRASH_BOUNDARY_OFFSET: float = 20.0   # Crash boundary matches 20m mountain shoulder in three.jsx
    DEFAULT_SEED: float = 1170.0
    MAX_LOOKAHEAD_DIST: float = 300.0
    RAY_ANGLES_RAD: Tuple[float, ...] = (
        -1.309,  # -75 deg
        -0.785,  # -45 deg
        -0.523,  # -30 deg
        -0.261,  # -15 deg
         0.0,    #   0 deg
         0.261,  # +15 deg
         0.523,  # +30 deg
         0.785,  # +45 deg
         1.309,  # +75 deg
    )
    CENTERLINE_LOOKAHEADS: Tuple[float, ...] = (5.0, 15.0, 30.0, 55.0)
    ELEVATION_LOOKAHEADS: Tuple[float, ...] = (5.0, 15.0, 35.0)
    LIDAR_MAX_DIST: float = 60.0


@dataclass(frozen=True)
class VehicleConfig:
    """Vehicle Dynamics Constants matching Rapier3D vehicle in three.jsx."""
    MASS: float = 1500.0                    # Vehicle mass (kg)
    NORMAL_MAX_SPEED: float = 40.0          # Normal top speed (m/s) ~144 km/h
    BOOST_MAX_SPEED: float = 65.0           # Shift Nitro top speed (m/s) ~234 km/h
    NORMAL_ACCEL_FORCE: float = 1500.0 * 18.0  # 27,000 N
    BOOST_ACCEL_FORCE: float = 1500.0 * 40.0   # 60,000 N (~2.22x boost)
    BRAKE_FORCE: float = 1500.0 * 30.0         # 45,000 N
    MAX_STEER_ANGLE: float = 0.40           # ~23 degrees in radians
    STEER_RESPONSE_RATE: float = 12.0       # Steering smoothing factor
    WHEELBASE: float = 2.55                 # Wheelbase length (meters)
    LATERAL_GRIP_DAMPING: float = 0.85      # Lateral tire slip dampening
    MAX_TIRE_LAT_ACCEL: float = 22.0        # Max lateral cornering acceleration (~2.24g) matching Rapier downforce grip
    PHYSICS_DT: float = 1.0 / 60.0          # 60 Hz simulation time-step
    SHIFT_THRESHOLD: float = 0.0            # Action[2] > 0.0 triggers nitro boost (symmetric 0-boundary)


@dataclass(frozen=True)
class RewardConfig:
    """Robust Highway Path-Following & Target Interception Reward Formulation."""
    FORWARD_PROGRESS_WEIGHT: float = 2.5    # Continuous longitudinal progress along road corridor
    SPEED_WEIGHT: float = 2.0               # Positive reward for maintaining high forward velocity
    SPEED_NORMALIZER: float = 45.0          # 45 m/s (~162 km/h) normalizer
    ROAD_STAY_REWARD: float = 1.5           # Direct reward for driving on tarmac
    CENTERLINE_WEIGHT: float = 0.0          # ZERO centerline bias - car is free to maneuver across all lanes
    TARGET_HEADING_WEIGHT: float = 2.0      # Guidance alignment towards target beacon
    TARGET_ARRIVAL_BONUS: float = 30.0      # Scaled bonus for PHYSICALLY touching target coordinates
    TARGET_MISS_PENALTY: float = -20.0      # Penalty for passing target without touching it
    TARGET_ARRIVAL_RADIUS: float = 3.5      # Physical touch radius (3.5 meters: car chassis physically collides with beacon ring)
    OFF_ROAD_BASE_PENALTY: float = -6.0     # Flat penalty as soon as car leaves tarmac
    OFF_ROAD_PENALTY_SCALE: float = -3.0    # Linear penalty per meter outside tarmac boundary
    STANDSTILL_PENALTY: float = -5.0        # Active penalty for crawling or standing still
    REVERSE_PENALTY: float = -1.5           # Penalty for driving backwards
    AIRBORNE_PENALTY: float = -3.0          # Penalty for being airborne / jumping off road
    AIRBORNE_CRASH_PENALTY: float = -10.0   # Penalty if airborne for prolonged steps
    TACTICAL_BOOST_REWARD: float = 12.0     # Direct reward for nitro boosting on straight road
    STEER_JERK_PENALTY: float = 0.01        # Smooth steering (dSteer^2)
    THROTTLE_JERK_PENALTY: float = 0.005    # Smooth throttle (dThrottle^2)
    CRASH_PENALTY: float = -25.0            # Normalized off-road crash penalty


@dataclass(frozen=True)
class ModelConfig:
    """Higher-Capacity Twin Actor-Critic MLP Architecture Constants."""
    OBS_DIM: int = 30
    ACTION_DIM: int = 3
    ACTOR_LAYERS: Tuple[int, ...] = (256, 256, 128, 64)
    CRITIC_LAYERS: Tuple[int, ...] = (256, 256, 128, 64)
    USE_LAYER_NORM: bool = True
    ACTIVATION: str = "ELU"


@dataclass(frozen=True)
class TrainingConfig:
    """PPO Vectorized Multi-Worker Hyperparameters."""
    NUM_WORKERS: int = 4                    # 4 parallel CPU simulation environments (matched to 4 CPU cores)
    N_STEPS: int = 512                      # Rollout steps per env (total batch = 2,048)
    BATCH_SIZE: int = 128                   # Mini-batch size optimized for fast convergence
    N_EPOCHS: int = 6                       # PPO optimization epochs per rollout
    LEARNING_RATE: float = 1e-4             # Adam learning rate for stable policy refinement
    GAMMA: float = 0.99                     # Discount factor (stable returns)
    GAE_LAMBDA: float = 0.95                # GAE lambda
    CLIP_RANGE: float = 0.20                # PPO clip ratio
    ENT_COEF: float = 0.005                 # Entropy coefficient for stable exploration
    VF_COEF: float = 0.25                   # Value function loss coefficient (avoids critic dominating actor gradient)
    MAX_GRAD_NORM: float = 0.50             # Gradient clipping threshold
    TOTAL_TIMESTEPS: int = 150_000          # Stage 1 (30k) + Stage 2 (120k) total steps
    STAGE_1_TIMESTEPS: int = 30_000         # Stage 1 target-homing steering mastery before nitro
    MAX_EPISODE_STEPS: int = 2000           # Episode truncation threshold

    # File Paths
    CHECKPOINT_DIR: str = os.path.join(os.path.dirname(__file__), "checkpoints")
    TENSORBOARD_DIR: str = os.path.join(os.path.dirname(__file__), "tensorboard_logs")
    FINAL_MODEL_PATH: str = os.path.join(os.path.dirname(__file__), "checkpoints", "car_agent_final")
    ONNX_OUTPUT_PATH: str = os.path.join(os.path.dirname(__file__), "..", "public", "models", "car_agent.onnx")


ROAD_CONFIG = RoadConfig()
VEHICLE_CONFIG = VehicleConfig()
REWARD_CONFIG = RewardConfig()
MODEL_CONFIG = ModelConfig()
TRAIN_CONFIG = TrainingConfig()
