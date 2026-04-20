"""
Evaluation of our MAPPO agent vs the CEIA baseline.

Follows the same pattern as watch.py and example_team_agent/agent.py:
- wrap each trained model as an AgentInterface
- run a simple game loop (no Ray, no Trainer)

The CEIA checkpoint weights are loaded directly to avoid Ray version compatibility issues.
We use a custom Unpickler that stubs out Ray classes so they are never imported — avoiding
numpy / Ray version conflicts entirely.
"""

import io
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
from soccer_twos import AgentInterface


# ---------------------------------------------------------------------------
# CEIA baseline — loaded directly from the checkpoint, no Ray needed
# ---------------------------------------------------------------------------
_CHECKPOINT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "ceia_baseline_agent/ray_results/PPO_selfplay_twos"
    "/PPO_Soccer_f475e_00000_0_2021-09-19_15-54-02"
    "/checkpoint_002449/checkpoint-2449",
)


class _Stub:
    """Stand-in for any Ray class we don't actually need."""
    def __init__(self, *a, **kw): pass
    def __setstate__(self, s): self.__dict__.update(s) if isinstance(s, dict) else None


class _SafeUnpickler(pickle.Unpickler):
    """Unpickle the Ray checkpoint without importing any Ray or gym modules."""
    def find_class(self, module, name):
        if module.startswith(("ray.", "gym.", "gymnasium.")):
            return _Stub
        return super().find_class(module, name)


def _load_ceia_weights():
    with open(_CHECKPOINT_PATH, "rb") as f:
        data = pickle.load(f)
    worker = _SafeUnpickler(io.BytesIO(data["worker"])).load()
    return worker["state"]["default"]


class _CeiaNet(nn.Module):
    """FC network that matches the RLib checkpoint: 336 -> 256 -> 256 -> 9 logits."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(336, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
        )
        self.logits = nn.Linear(256, 9)  # 3 branches × 3 actions

    def forward(self, x):
        return self.logits(self.hidden(x))


class CeiaTeamAgent(AgentInterface):
    """CEIA PPO baseline loaded directly from the checkpoint."""

    def __init__(self, env=None, device="cpu"):
        super().__init__()
        self.device = device
        self.net = _CeiaNet().to(self.device)

        weights = _load_ceia_weights()

        # Map checkpoint keys -> our nn.Sequential weight names
        state_dict = {
            "hidden.0.weight": torch.tensor(np.array(weights["_hidden_layers.0._model.0.weight"])),
            "hidden.0.bias":   torch.tensor(np.array(weights["_hidden_layers.0._model.0.bias"])),
            "hidden.2.weight": torch.tensor(np.array(weights["_hidden_layers.1._model.0.weight"])),
            "hidden.2.bias":   torch.tensor(np.array(weights["_hidden_layers.1._model.0.bias"])),
            "logits.weight":   torch.tensor(np.array(weights["_logits._model.0.weight"])),
            "logits.bias":     torch.tensor(np.array(weights["_logits._model.0.bias"])),
        }
        self.net.load_state_dict(state_dict)
        self.net.eval()

    @torch.no_grad()
    def act(self, observation):
        """observation: {player_id: np.ndarray(336,)}"""
        actions = {}
        player_ids = list(observation.keys())
        obs_list = [observation[pid] for pid in player_ids]
        
        # Batch observations to compute all at once on the correct device
        obs_t = torch.FloatTensor(np.array(obs_list)).to(self.device)  # (N, 336)
        logits = self.net(obs_t)  # (N, 9)
        
        for idx, player_id in enumerate(player_ids):
            player_logits = logits[idx]
            # sample from each of the 3 branches independently
            action = torch.stack([
                torch.distributions.Categorical(logits=player_logits[i*3:(i+1)*3]).sample()
                for i in range(3)
            ])
            actions[player_id] = action.cpu().numpy()
        return actions


# ---------------------------------------------------------------------------
# Our MAPPO agent wrapped as an AgentInterface
# ---------------------------------------------------------------------------
class MAPPOTeamAgent(AgentInterface):
    """Wraps team0_agent (acts for both players) as a soccer_twos AgentInterface."""

    def __init__(self, agent, device, num_branches):
        super().__init__()
        self.agent = agent
        self.device = device
        self.num_branches = num_branches
        self._reset_lstm()

    def _reset_lstm(self):
        self.lstm_state = self.agent.get_initial_state(batch_size=1, device=self.device)

    @torch.no_grad()
    def act(self, observation):
        """observation: {player_id: np.ndarray(336,)}"""
        player_ids = sorted(observation.keys())
        team_obs = np.concatenate([observation[pid] for pid in player_ids])
        team_obs_t = torch.FloatTensor(team_obs).unsqueeze(0).to(self.device)
        done_t = torch.zeros(1, device=self.device)

        action, _, _, _, self.lstm_state = self.agent.get_action_and_value(
            team_obs_t, self.lstm_state, done_t
        )
        action_np = action[0].cpu().numpy()
        return {
            player_ids[0]: action_np[: self.num_branches],
            player_ids[1]: action_np[self.num_branches :],
        }


# ---------------------------------------------------------------------------
# Evaluation loop (pattern from watch.py)
# ---------------------------------------------------------------------------
def run_eval(agent, ceia_agent, eval_env, n_games, horizon_len, device, num_branches):
    """
    Run exactly n_games. Each game ends on a goal OR after horizon_len steps.

    Outcome per game:
      - Our team scores first → win
      - CEIA scores first     → loss
      - No goal within horizon_len steps → draw

    wins + losses + draws == n_games always.
    Returns (wins, draws, losses) from our agent's perspective.
    """
    our_agent = MAPPOTeamAgent(agent, device, num_branches)
    agent.eval()
    wins = draws = losses = 0

    for _ in range(n_games):
        obs = eval_env.reset()
        our_agent._reset_lstm()
        result = "draw"

        for _ in range(horizon_len):
            our_actions  = our_agent.act({0: obs[0], 1: obs[1]})
            ceia_actions = ceia_agent.act({0: obs[2], 1: obs[3]})
            actions = {
                0: our_actions[0],
                1: our_actions[1],
                2: ceia_actions[0],
                3: ceia_actions[1],
            }
            obs, reward, done_dict, _ = eval_env.step(actions)

            if done_dict["__all__"]:
                game_reward = reward[0] + reward[1]
                result = "win" if game_reward > 0 else "loss"
                break

        if result == "win":
            wins += 1
        elif result == "loss":
            losses += 1
        else:
            draws += 1

    agent.train()
    return wins, draws, losses
