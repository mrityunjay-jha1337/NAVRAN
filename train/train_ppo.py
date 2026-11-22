"""
Vectorized Multi-Worker PPO Headless Training Pipeline.
Optimized for 4 CPU Simulation Workers with 2-Stage Curriculum Learning.
Stage 1: Road following, centerline keeping, and initial target interception.
Stage 2: Shift Nitro Boost unlocked for ultra-high speed highway driving.
"""

import os
import sys
from typing import Callable, Optional, Dict, Any

# Ensure train directory is in path
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

try:
    import torch
except ImportError:
    torch = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
    from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList
except ImportError:
    PPO = None
    SubprocVecEnv = None
    DummyVecEnv = None
    CheckpointCallback = None
    CallbackList = None
    BaseCallback = object

from config import TRAIN_CONFIG, MODEL_CONFIG, REWARD_CONFIG
from car_env import CarDashEnv
from export_onnx import export_policy_to_onnx


class CurriculumCallback(BaseCallback):
    """
    Two-Stage Curriculum Transition Callback.
    Stage 1: Car learns road-following, centerline tracking, and basic target interception.
    Stage 2: Promotes agent to full Nitro Boost and high-speed target navigation.
    """

    def __init__(self, transition_timestep: int = 100_000, verbose: int = 1):
        super().__init__(verbose)
        self.transition_timestep = transition_timestep
        self.stage_switched = False

    def _on_step(self) -> bool:
        if not self.stage_switched and self.num_timesteps >= self.transition_timestep:
            self.stage_switched = True
            if self.verbose > 0:
                print("\n" + "=" * 70)
                print(f"[CURRICULUM PROMOTION] Timestep {self.num_timesteps:,} reached!")
                print(">>> PROMOTING TO STAGE 2: NITRO BOOST & HIGH-SPEED NAVIGATION UNLOCKED <<<")
                print("=" * 70 + "\n")
            try:
                self.training_env.env_method("set_stage", 2)
            except Exception as e:
                if self.verbose > 0:
                    print(f"[Curriculum Callback] Notice on set_stage: {e}")
        return True


def make_env(stage: int = 1) -> Callable[[], CarDashEnv]:
    """Helper factory generating isolated environment instances for parallel workers."""
    def _init() -> CarDashEnv:
        return CarDashEnv(curriculum_stage=stage)
    return _init


def build_vectorized_env(num_workers: int = 4, stage: int = 1):
    """Creates vectorized parallel environments across CPU cores."""
    if SubprocVecEnv is None:
        raise ImportError("stable-baselines3 is required to create vectorized environments.")

    if num_workers <= 1:
        return DummyVecEnv([make_env(stage=stage)])

    return SubprocVecEnv([make_env(stage=stage) for _ in range(num_workers)])


def build_ppo_trainer(
    env,
    device: Optional[str] = None,
    learning_rate: float = TRAIN_CONFIG.LEARNING_RATE,
    tensorboard_log: Optional[str] = TRAIN_CONFIG.TENSORBOARD_DIR
) -> PPO:
    """Instantiates the PPO policy with ELU activations and decoupled MLP layers."""
    if PPO is None:
        raise ImportError("stable-baselines3 is required to initialize PPO trainer.")

    if device is None:
        device = "cuda" if (torch and torch.cuda.is_available()) else "cpu"

    print(f"[Training Init] Utilizing compute device: {device.upper()}")

    policy_kwargs = dict(
        activation_fn=torch.nn.ELU,
        net_arch=dict(
            pi=list(MODEL_CONFIG.ACTOR_LAYERS),
            vf=list(MODEL_CONFIG.CRITIC_LAYERS)
        )
    )

    try:
        import tensorboard
        tb_log = tensorboard_log
    except ImportError:
        tb_log = None

    model = PPO(
        policy="MlpPolicy",
        env=env,
        policy_kwargs=policy_kwargs,
        learning_rate=learning_rate,
        n_steps=TRAIN_CONFIG.N_STEPS,
        batch_size=TRAIN_CONFIG.BATCH_SIZE,
        n_epochs=TRAIN_CONFIG.N_EPOCHS,
        gamma=TRAIN_CONFIG.GAMMA,
        gae_lambda=TRAIN_CONFIG.GAE_LAMBDA,
        clip_range=TRAIN_CONFIG.CLIP_RANGE,
        ent_coef=TRAIN_CONFIG.ENT_COEF,
        vf_coef=TRAIN_CONFIG.VF_COEF,
        max_grad_norm=TRAIN_CONFIG.MAX_GRAD_NORM,
        verbose=1,
        tensorboard_log=tb_log,
        device=device
    )

    return model


def evaluate_policy(model_path: str, num_episodes: int = 5, stage: int = 2) -> Dict[str, Any]:
    """
    Evaluates the trained model over deterministic evaluation seeds.
    Tracks distance traveled, average/max speed, and target touches.
    """
    print("\n" + "=" * 70)
    print("EVALUATING TRAINED PPO DRIVING POLICY")
    print("=" * 70)

    if not model_path.endswith(".zip") and not os.path.exists(model_path):
        model_path = model_path + ".zip"

    model = PPO.load(model_path, device="cpu")
    env = CarDashEnv(curriculum_stage=stage)

    total_distance = 0.0
    total_targets = 0
    total_boost_steps = 0
    total_steps_all = 0
    speeds = []
    max_speeds = []
    crashes = 0

    eval_seeds = [1170.0, 42.0, 200.0, 300.0, 400.0][:num_episodes]

    for ep, seed in enumerate(eval_seeds):
        obs, _ = env.reset(seed=int(seed), options={"road_seed": seed})
        ep_reward = 0.0
        ep_steps = 0
        ep_boost_steps = 0
        ep_max_speed = 0.0
        ep_speeds = []
        targets_hit = 0

        while ep_steps < 2000:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_steps += 1

            if info.get("is_boosting", False):
                ep_boost_steps += 1

            speed_kmh = info["speed_kmh"]
            ep_speeds.append(speed_kmh)
            if speed_kmh > ep_max_speed:
                ep_max_speed = speed_kmh

            if info.get("target_touch", False) or reward >= REWARD_CONFIG.TARGET_ARRIVAL_BONUS:  # Physical target hit
                targets_hit += 1

            if terminated or truncated:
                if terminated:
                    crashes += 1
                break

        dist = env.pos_x
        avg_speed = float(np.mean(ep_speeds)) if ep_speeds else 0.0
        total_distance += dist
        total_targets += targets_hit
        total_boost_steps += ep_boost_steps
        total_steps_all += ep_steps
        speeds.append(avg_speed)
        max_speeds.append(ep_max_speed)
        boost_pct = (ep_boost_steps / max(1, ep_steps)) * 100.0

        print(
            f"  Episode {ep + 1} (Seed {seed}): "
            f"Dist={dist:7.1f}m | "
            f"Targets Hit={targets_hit:2d} | "
            f"Avg Speed={avg_speed:5.1f} km/h | "
            f"Max Speed={ep_max_speed:5.1f} km/h | "
            f"Boost={boost_pct:4.1f}% | "
            f"Steps={ep_steps:4d} | "
            f"Status={'CRASH' if terminated else 'CLEAR'}"
        )

    overall_boost_pct = (total_boost_steps / max(1, total_steps_all)) * 100.0
    summary = {
        "mean_distance": total_distance / num_episodes,
        "total_targets": total_targets,
        "mean_speed_kmh": float(np.mean(speeds)),
        "max_speed_kmh": float(np.max(max_speeds)),
        "boost_percentage": overall_boost_pct,
        "crashes": crashes,
    }
    print("-" * 70)
    print(f"  Summary -> Mean Dist: {summary['mean_distance']:.1f}m | Targets Touched: {summary['total_targets']} | Avg Speed: {summary['mean_speed_kmh']:.1f} km/h | Top Speed: {summary['max_speed_kmh']:.1f} km/h | Boost: {overall_boost_pct:.1f}% | Crashes: {crashes}/{num_episodes}")
    print("=" * 70 + "\n")
    return summary


def start_training(
    total_timesteps: int = TRAIN_CONFIG.TOTAL_TIMESTEPS,
    num_workers: int = 4,
    stage: int = 1,
    resume_from: Optional[str] = None,
    reset_boost_head: bool = False
):
    """Executes the curriculum training loop and auto-exports to ONNX."""
    os.makedirs(TRAIN_CONFIG.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(TRAIN_CONFIG.TENSORBOARD_DIR, exist_ok=True)

    print("=" * 70)
    print("STARTING GOAL-CONDITIONED AUTONOMOUS CAR PPO TRAINING")
    print(f"Total Timesteps  : {total_timesteps:,}")
    print(f"Parallel Workers : {num_workers}")
    print(f"Starting Stage   : {stage}")
    print(f"Reset Boost Head : {reset_boost_head}")
    print(f"TensorBoard Dir  : {TRAIN_CONFIG.TENSORBOARD_DIR}")
    print("=" * 70)

    env = build_vectorized_env(num_workers=num_workers, stage=stage)

    if resume_from and os.path.exists(resume_from):
        print(f"[Resume] Loading existing checkpoint from: {resume_from}")
        model = PPO.load(
            resume_from,
            env=env,
            custom_objects={
                "vf_coef": TRAIN_CONFIG.VF_COEF,
                "ent_coef": TRAIN_CONFIG.ENT_COEF,
                "learning_rate": 3e-4,
                "gamma": TRAIN_CONFIG.GAMMA,
            }
        )
        if reset_boost_head:
            print("[Reset] Re-centering boost action head to 0.0 for unbiased tactical nitro exploration...")
            model.policy.action_net.weight.data[2] = 0.0
            model.policy.action_net.bias.data[2] = 0.0
    else:
        model = build_ppo_trainer(env=env)

    # Callbacks: Checkpoint + 2-Stage Curriculum Transition
    checkpoint_callback = CheckpointCallback(
        save_freq=max(5_000, 50_000 // num_workers),
        save_path=TRAIN_CONFIG.CHECKPOINT_DIR,
        name_prefix="car_agent_step"
    )

    curriculum_callback = CurriculumCallback(
        transition_timestep=min(total_timesteps // 3, TRAIN_CONFIG.STAGE_1_TIMESTEPS)
    )

    callbacks = CallbackList([checkpoint_callback, curriculum_callback])

    if stage >= 2:
        curriculum_callback.stage_switched = True

    try:
        import tqdm
        import rich
        has_progress_bar = True
    except ImportError:
        has_progress_bar = False

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        progress_bar=has_progress_bar,
        reset_num_timesteps=True
    )

    # Save final model
    model.save(TRAIN_CONFIG.FINAL_MODEL_PATH)
    print(f"\n[Training Complete] Final model saved successfully to: {TRAIN_CONFIG.FINAL_MODEL_PATH}.zip")
    env.close()

    # Automatically export final model to ONNX for Three.js
    print("\n[Export] Auto-exporting final policy to browser ONNX...")
    export_policy_to_onnx(
        checkpoint_path=TRAIN_CONFIG.FINAL_MODEL_PATH + ".zip",
        output_path=TRAIN_CONFIG.ONNX_OUTPUT_PATH
    )

    # Run evaluation
    evaluate_policy(TRAIN_CONFIG.FINAL_MODEL_PATH + ".zip", num_episodes=5)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=TRAIN_CONFIG.TOTAL_TIMESTEPS)
    parser.add_argument("--workers", type=int, default=TRAIN_CONFIG.NUM_WORKERS)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--reset-boost-head", action="store_true", default=False)
    args = parser.parse_args()

    start_training(
        total_timesteps=args.timesteps,
        num_workers=args.workers,
        stage=args.stage,
        resume_from=args.resume,
        reset_boost_head=args.reset_boost_head
    )
