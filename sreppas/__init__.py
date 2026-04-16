import os
from typing import Dict
from glob import glob

import gym
import numpy as np
import torch
from soccer_twos import AgentInterface

from .agent_architectures import Agent

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _default_model_path() -> str:
    """
    Resolve a checkpoint path for watch/eval runs.

    Priority:
    1. `SREPPAS_MODEL_PATH` environment variable, if set.
    2. Latest checkpoint found under `models_*/agent_*.pth`.
    """
    env_path = os.environ.get("SREPPAS_MODEL_PATH")
    if env_path:
        return os.path.abspath(env_path)

    candidates = []
    for path in glob(os.path.join(_REPO_ROOT, "models_*", "agent_*.pth")):
        filename = os.path.basename(path)
        stem = os.path.splitext(filename)[0]
        try:
            episode = int(stem.split("_")[-1])
        except ValueError:
            continue
        candidates.append((episode, os.path.getmtime(path), path))

    if not candidates:
        raise FileNotFoundError(
            "No model checkpoint found. Set SREPPAS_MODEL_PATH or place a checkpoint under models_*/agent_*.pth"
        )

    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[-1][2]

OBS_DIM = 336
ACTION_BRANCHES = [3, 3, 3]


class MAPPOAgent(AgentInterface):
    """Trained MAPPO agent for Soccer-Twos."""

    def __init__(self, env: gym.Env):
        super().__init__()
        self.device = torch.device("cpu")

        self.agent = Agent(OBS_DIM, ACTION_BRANCHES).to(self.device)
        model_path = _default_model_path()
        print(f"Loading MAPPO checkpoint from {model_path}")
        state_dict = torch.load(model_path, map_location=self.device)
        self.agent.load_state_dict(state_dict)
        self.agent.eval()

    @torch.no_grad()
    def act(self, observation: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        """
        Args:
            observation: dict mapping player_id -> obs array of shape (336,)
        Returns:
            actions: dict mapping player_id -> action array of shape (3,)
        """
        player_ids = sorted(observation.keys())

        # Build team obs by concatenating both teammates (pad with zeros if only 1 player)
        obs_list = [observation[pid] for pid in player_ids]
        while len(obs_list) < 2:
            obs_list.append(np.zeros(OBS_DIM, dtype=np.float32))

        team_obs = np.concatenate(obs_list)  # (OBS_DIM * 2,)
        team_obs_t = torch.tensor(team_obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        joint_action_t, _, _, _ = self.agent.get_action_and_value(team_obs_t)
        joint_action = joint_action_t.squeeze(0).cpu().numpy()

        num_branches = len(ACTION_BRANCHES)
        actions = {}
        for idx, pid in enumerate(player_ids):
            start = idx * num_branches
            end = start + num_branches
            actions[pid] = joint_action[start:end]

        return actions
