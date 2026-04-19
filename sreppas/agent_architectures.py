import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


class Agent(nn.Module):
    """
    MAPPO agent for Soccer-Twos with LSTM recurrency.

    Two agents on the same team share one instance of this network.
    - Actor  : team obs (obs_dim * 2,) + LSTM hidden state -> MultiDiscrete action
    - Critic : team obs (obs_dim * 2,) + LSTM hidden state -> scalar value (centralized)

    The LSTM hidden state (h, c) must be maintained externally and passed in at
    each step during rollout collection, then reset at episode boundaries.
    """

    def __init__(self, obs_dim, action_branches, hidden_size=256):
        """
        Args:
            obs_dim         : int, dimension of a single agent's observation (336 for soccer-twos)
            action_branches : sequence of ints, number of choices per branch (e.g. [3, 3, 3])
            hidden_size     : int, size of encoder output and LSTM hidden state
        """
        super().__init__()
        self.num_branches = len(action_branches)
        self.hidden_size = hidden_size

        # Pre-LSTM feature extractor
        self.encoder = nn.Sequential(
            self.layer_init(nn.Linear(2 * obs_dim, 256)),
            nn.ReLU(),
            self.layer_init(nn.Linear(256, 512)),
            nn.ReLU(),
            self.layer_init(nn.Linear(512, 256)),
            nn.ReLU(),
        )

        # Recurrent core
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param)

        # Two sets of actor heads: first num_branches for agent 0, next for agent 1
        self.actor_heads = nn.ModuleList([
            self.layer_init(nn.Linear(hidden_size, n), std=0.01)
            for n in list(action_branches) * 2
        ])

        # Centralized critic
        self.critic_network = nn.Sequential(
            self.layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
        )
        self.critic = self.layer_init(nn.Linear(hidden_size, 1), std=1)

    def get_initial_state(self, batch_size=1, device=None):
        """Return zeroed (h, c) LSTM state. Shape: (1, batch, hidden_size)."""
        h = torch.zeros(1, batch_size, self.hidden_size)
        c = torch.zeros(1, batch_size, self.hidden_size)
        if device is not None:
            h, c = h.to(device), c.to(device)
        return h, c

    def _run_lstm(self, team_obs, lstm_state, done):
        """
        Run obs through encoder + LSTM. 
        Handles both single steps (batch, obs_dim) and sequences (batch, seq_len, obs_dim).
        """
        # Determine if we are processing a sequence (during update) or a single step (during rollout)
        is_sequence = team_obs.dim() == 3
        if not is_sequence:
            team_obs = team_obs.unsqueeze(1)
            done = done.unsqueeze(1)

        batch_size, seq_len, _ = team_obs.shape
        x = self.encoder(team_obs)  # (batch, seq_len, hidden_size)

        h, c = lstm_state
        lstm_outputs = []

        # Manually unroll the sequence to catch 'done' flags mid-sequence
        for t in range(seq_len):
            # Zero out hidden state if an episode ended at this specific timestep
            mask = (1.0 - done[:, t]).view(1, -1, 1)
            h = h * mask
            c = c * mask

            # Step the LSTM one frame at a time. Expects (batch, seq=1, input_size)
            out, (h, c) = self.lstm(x[:, t:t+1, :], (h, c))
            lstm_outputs.append(out)

        # Re-stack into (batch, seq_len, hidden_size)
        out = torch.cat(lstm_outputs, dim=1)

        # If it was a single step, squeeze the sequence dimension back out
        if not is_sequence:
            out = out.squeeze(1)

        return out, (h, c)

    def get_value(self, team_obs, lstm_state, done):
        hidden, new_state = self._run_lstm(team_obs, lstm_state, done)
        return self.critic(self.critic_network(hidden)), new_state

    def get_action_and_value(self, team_obs, lstm_state, done, action=None):
        hidden, new_state = self._run_lstm(team_obs, lstm_state, done)
        
        # PyTorch Categorical can handle arbitrary tensor dimensions automatically
        dists = [Categorical(logits=head(hidden)) for head in self.actor_heads]

        if action is None:
            # Sample new actions
            action = torch.stack([d.sample() for d in dists], dim=-1)

        # Use the ellipsis (...) to handle both 1D and 2D action inputs cleanly
        log_prob = sum(d.log_prob(action[..., i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        value = self.critic(self.critic_network(hidden))

        return action, log_prob, entropy, value, new_state

    def layer_init(self, layer, std=np.sqrt(2), bias_const=0.0):
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer
