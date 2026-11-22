import os
import sys
import pytest
import torch

_TRAIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TRAIN_DIR not in sys.path:
    sys.path.insert(0, _TRAIN_DIR)

from network import ActorNetwork, CriticNetwork, TwinActorCritic
from config import MODEL_CONFIG


def test_actor_forward_pass():
    actor = ActorNetwork(obs_dim=MODEL_CONFIG.OBS_DIM, action_dim=MODEL_CONFIG.ACTION_DIM)
    dummy_obs = torch.randn(2, MODEL_CONFIG.OBS_DIM)
    action = actor(dummy_obs)
    assert action.shape == (2, MODEL_CONFIG.ACTION_DIM)
    assert torch.all(action >= -1.0) and torch.all(action <= 1.0)


def test_actor_sample_action():
    actor = ActorNetwork(obs_dim=MODEL_CONFIG.OBS_DIM, action_dim=MODEL_CONFIG.ACTION_DIM)
    dummy_obs = torch.randn(2, MODEL_CONFIG.OBS_DIM)
    action, log_prob, mean = actor.sample_action(dummy_obs)
    assert action.shape == (2, MODEL_CONFIG.ACTION_DIM)
    assert log_prob.shape == (2,)
    assert mean.shape == (2, MODEL_CONFIG.ACTION_DIM)


def test_critic_forward_pass():
    critic = CriticNetwork(obs_dim=MODEL_CONFIG.OBS_DIM)
    dummy_obs = torch.randn(2, MODEL_CONFIG.OBS_DIM)
    value = critic(dummy_obs)
    assert value.shape == (2, 1)


def test_twin_actor_critic():
    model = TwinActorCritic()
    dummy_obs = torch.randn(4, MODEL_CONFIG.OBS_DIM)
    action, value = model(dummy_obs)
    assert action.shape == (4, MODEL_CONFIG.ACTION_DIM)
    assert value.shape == (4, 1)
