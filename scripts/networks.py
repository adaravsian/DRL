import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


# ---------------------------------------------------------------------------
# Module-level helpers (shared by both network classes)
# ---------------------------------------------------------------------------

def _layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _init_lstm(lstm):
    for name, param in lstm.named_parameters():
        if "bias" in name:
            nn.init.constant_(param, 0)
        elif "weight" in name:
            nn.init.orthogonal_(param)


def _run_lstm(encoder, lstm, team_obs, lstm_state, done):
    """
    Pass team_obs through encoder then LSTM, respecting episode boundaries in done.
    Handles both single-step inference (batch, obs_dim) and
    sequence BPTT (batch, seq_len, obs_dim).

    Returns (hidden, new_lstm_state).
    """
    is_sequence = team_obs.dim() == 3
    if not is_sequence:
        team_obs = team_obs.unsqueeze(1)
        done = done.unsqueeze(1)

    batch_size, seq_len, _ = team_obs.shape
    x = encoder(team_obs)  # (batch, seq_len, hidden_size)

    h, c = lstm_state
    outputs = []
    for t in range(seq_len):
        mask = (1.0 - done[:, t]).view(1, -1, 1)
        h = h * mask
        c = c * mask
        out, (h, c) = lstm(x[:, t:t+1, :], (h, c))
        outputs.append(out)

    out = torch.cat(outputs, dim=1)
    if not is_sequence:
        out = out.squeeze(1)
    return out, (h, c)


# ---------------------------------------------------------------------------
# Standalone networks
# ---------------------------------------------------------------------------

class ActorNetwork(nn.Module):
    """
    Recurrent actor: obs encoder -> LSTM -> per-branch action heads.

    Manages its own LSTM state (h, c).
    Two agents on the same team share one instance.
    """

    def __init__(self, obs_dim, action_branches, hidden_size=1024):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_branches = len(action_branches)

        self.encoder = nn.Sequential(
            _layer_init(nn.Linear(2 * obs_dim, 512)),
            nn.ReLU(),
            _layer_init(nn.Linear(512, hidden_size)),
            nn.ReLU(),
            _layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.ReLU(),
            _layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        _init_lstm(self.lstm)

        # Two sets of heads: first num_branches for agent 0, next for agent 1
        self.heads = nn.ModuleList([
            _layer_init(nn.Linear(hidden_size, n), std=0.01)
            for n in list(action_branches) * 2
        ])

    def get_initial_state(self, batch_size=1, device=None):
        """Returns zeroed (h, c). Shape: (1, batch_size, hidden_size)."""
        h = torch.zeros(1, batch_size, self.hidden_size)
        c = torch.zeros(1, batch_size, self.hidden_size)
        if device is not None:
            h, c = h.to(device), c.to(device)
        return h, c

    def forward(self, team_obs, lstm_state, done, action=None):
        """
        Returns (action, log_prob, entropy, new_lstm_state).
        Pass action to evaluate existing actions instead of sampling.
        """
        hidden, new_state = _run_lstm(self.encoder, self.lstm, team_obs, lstm_state, done)
        dists = [Categorical(logits=head(hidden)) for head in self.heads]

        if action is None:
            action = torch.stack([d.sample() for d in dists], dim=-1)

        log_prob = sum(d.log_prob(action[..., i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        return action, log_prob, entropy, new_state


class CriticNetwork(nn.Module):
    """
    Recurrent centralized critic: obs encoder -> LSTM -> MLP -> scalar value.

    Manages its own LSTM state (h, c), independent of the actor.
    """

    def __init__(self, obs_dim, hidden_size=1024):
        super().__init__()
        self.hidden_size = hidden_size

        self.encoder = nn.Sequential(
            _layer_init(nn.Linear(2 * obs_dim, 512)),
            nn.ReLU(),
            _layer_init(nn.Linear(512, hidden_size)),
            nn.ReLU(),
            _layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.ReLU(),
            _layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        _init_lstm(self.lstm)

        self.mlp = nn.Sequential(
            _layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
        )
        self.head = _layer_init(nn.Linear(hidden_size, 1), std=1)

    def get_initial_state(self, batch_size=1, device=None):
        """Returns zeroed (h, c). Shape: (1, batch_size, hidden_size)."""
        h = torch.zeros(1, batch_size, self.hidden_size)
        c = torch.zeros(1, batch_size, self.hidden_size)
        if device is not None:
            h, c = h.to(device), c.to(device)
        return h, c

    def forward(self, team_obs, lstm_state, done):
        """Returns (value, new_lstm_state)."""
        hidden, new_state = _run_lstm(self.encoder, self.lstm, team_obs, lstm_state, done)
        return self.head(self.mlp(hidden)), new_state


# ---------------------------------------------------------------------------
# Agent wrapper
# ---------------------------------------------------------------------------

class Agent(nn.Module):
    """
    MAPPO Agent combining actor and critic.

    shared=True  (default)
        Actor and critic share a single encoder + LSTM (the actor's).
        The critic adds its own MLP head on top of the shared hidden state.
        LSTM is run once per forward pass; no parameter duplication.

    shared=False
        Actor (ActorNetwork) and critic (CriticNetwork) are fully independent:
        separate encoders, separate LSTMs, separate heads.
        Doubles the parameter count but allows the critic to develop its own
        representation independently of the policy.

    lstm_state is always ((h_actor, c_actor), (h_critic, c_critic)) in both modes.
    When shared=True, critic state mirrors actor state (they track the same LSTM).
    """

    def __init__(self, obs_dim, action_branches, hidden_size=1024, shared=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.shared = shared

        self.actor = ActorNetwork(obs_dim, action_branches, hidden_size)

        if shared:
            # Critic head only — encoder + LSTM come from self.actor
            self.critic_mlp = nn.Sequential(
                _layer_init(nn.Linear(hidden_size, hidden_size)),
                nn.Tanh(),
            )
            self.critic_head = _layer_init(nn.Linear(hidden_size, 1), std=1)
        else:
            self.critic_net = CriticNetwork(obs_dim, hidden_size)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_initial_state(self, batch_size=1, device=None):
        """
        Returns ((h_actor, c_actor), (h_critic, c_critic)).
        Each tensor has shape (1, batch_size, hidden_size).
        """
        actor_state = self.actor.get_initial_state(batch_size, device)
        if self.shared:
            critic_state = self.actor.get_initial_state(batch_size, device)
        else:
            critic_state = self.critic_net.get_initial_state(batch_size, device)
        return actor_state, critic_state

    def get_value(self, team_obs, lstm_state, done):
        """Returns (value, new_lstm_state)."""
        actor_state, critic_state = lstm_state

        if self.shared:
            hidden, new_actor_state = _run_lstm(
                self.actor.encoder, self.actor.lstm, team_obs, actor_state, done
            )
            value = self.critic_head(self.critic_mlp(hidden))
            return value, (new_actor_state, new_actor_state)
        else:
            value, new_critic_state = self.critic_net(team_obs, critic_state, done)
            return value, (actor_state, new_critic_state)

    def get_action_and_value(self, team_obs, lstm_state, done, action=None):
        """Returns (action, log_prob, entropy, value, new_lstm_state)."""
        actor_state, critic_state = lstm_state

        if self.shared:
            # Run shared encoder + LSTM once; feed hidden to both actor heads and critic MLP
            hidden, new_actor_state = _run_lstm(
                self.actor.encoder, self.actor.lstm, team_obs, actor_state, done
            )
            dists = [Categorical(logits=head(hidden)) for head in self.actor.heads]
            if action is None:
                action = torch.stack([d.sample() for d in dists], dim=-1)
            log_prob = sum(d.log_prob(action[..., i]) for i, d in enumerate(dists))
            entropy = sum(d.entropy() for d in dists)
            value = self.critic_head(self.critic_mlp(hidden))
            new_state = (new_actor_state, new_actor_state)
        else:
            action, log_prob, entropy, new_actor_state = self.actor(
                team_obs, actor_state, done, action
            )
            value, new_critic_state = self.critic_net(team_obs, critic_state, done)
            new_state = (new_actor_state, new_critic_state)

        return action, log_prob, entropy, value, new_state
