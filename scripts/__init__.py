import os
from typing import Dict

import gym
import numpy as np
import torch
from soccer_twos import AgentInterface

from .networks import Agent
from . import agent_architectures as _old_arch

# Path to trained weights — defaults to agent_1000.pth next to this package
_DEFAULT_MODEL = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models_soccer_mappo__1__1776745685",
    "agent_6450.pth",
)

OBS_DIM = 336
ACTION_BRANCHES = [3, 3, 3]


class MAPPOAgent(AgentInterface):
    """Trained MAPPO agent for Soccer-Twos."""

    def __init__(self, env: gym.Env):
        super().__init__()
        self.device = torch.device("cpu")

        model_path = os.path.abspath(_DEFAULT_MODEL)
        state_dict = torch.load(model_path, map_location=self.device)

        # Detect which class and hidden_size were used when this checkpoint was saved.
        # Old agent_architectures.Agent: keys are "encoder.*", "actor_heads.*", "critic_network.*"
        # New networks.Agent shared=True:  keys are "actor.encoder.*", "critic_mlp.*"
        # New networks.Agent shared=False: keys are "actor.encoder.*", "critic_net.encoder.*"
        if "encoder.0.weight" in state_dict:
            # Old architecture — infer hidden_size from the encoder's last linear output dim
            hidden_size = state_dict["encoder.4.weight"].shape[0]
            self.agent = _old_arch.Agent(OBS_DIM, ACTION_BRANCHES, hidden_size=hidden_size).to(self.device)
        else:
            encoder_weights = sorted(
                [k for k in state_dict if k.startswith("actor.encoder.") and k.endswith(".weight")],
                key=lambda k: int(k.split(".")[2]),
            )   
            hidden_size = state_dict[encoder_weights[-1]].shape[0]
            shared = "critic_net.encoder.0.weight" not in state_dict
            self.agent = Agent(OBS_DIM, ACTION_BRANCHES, hidden_size=hidden_size, shared=shared).to(self.device)
        self.agent.load_state_dict(state_dict)
        self.agent.eval()

        self.lstm_state = self.agent.get_initial_state(batch_size=1, device=self.device)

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
        done_t = torch.zeros(1, device=self.device)

        # One forward pass gives actions for all 6 branches (3 per agent)
        action_t, _, _, _, self.lstm_state = self.agent.get_action_and_value(
            team_obs_t, self.lstm_state, done_t
        )
        # action_t shape: (1, 6) — first 3 branches for agent 0, last 3 for agent 1
        action_np = action_t.squeeze(0).cpu().numpy()

        num_branches = len(ACTION_BRANCHES)
        actions = {
            pid: action_np[i * num_branches : (i + 1) * num_branches]
            for i, pid in enumerate(player_ids)
        }
        return actions
