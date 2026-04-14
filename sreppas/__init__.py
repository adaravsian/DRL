import os
from typing import Dict

import gym
import numpy as np
import torch
from soccer_twos import AgentInterface

from .agent_architectures import Agent

# Path to trained weights — defaults to agent_1000.pth next to this package
_DEFAULT_MODEL = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models_soccer_mappo__1__1775882569",
    "agent_1000.pth",
)

OBS_DIM = 336
ACTION_BRANCHES = [3, 3, 3]


class MAPPOAgent(AgentInterface):
    """Trained MAPPO agent for Soccer-Twos."""

    def __init__(self, env: gym.Env):
        super().__init__()
        self.device = torch.device("cpu")

        self.agent = Agent(OBS_DIM, ACTION_BRANCHES).to(self.device)
        model_path = os.path.abspath(_DEFAULT_MODEL)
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

        actions = {}
        for pid in player_ids:
            obs_t = torch.tensor(
                observation[pid], dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            action_t, _, _, _ = self.agent.get_action_and_value(obs_t, team_obs_t)
            actions[pid] = action_t.squeeze(0).cpu().numpy()

        return actions
