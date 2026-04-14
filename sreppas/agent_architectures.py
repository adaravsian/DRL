import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


class Agent(nn.Module):
    """
    MAPPO agent for Soccer-Twos.

    Two agents on the same team share one instance of this network.
    - Actor  : individual obs (obs_dim,)         -> MultiDiscrete action
    - Critic : team obs (obs_dim * 2,)           -> scalar value (centralized per team)
    """

    def __init__(self, obs_dim, action_branches):
        """
        Args:
            obs_dim         : int, dimension of a single agent's observation (336 for soccer-twos)
            action_branches : sequence of ints, number of choices per branch (e.g. [3, 3, 3])
        """
        super().__init__()
        self.num_branches = len(action_branches)

        self.shared_network = nn.Sequential(
            self.layer_init(nn.Linear(2*obs_dim, 256)),
            nn.ReLU(),
            nn.Dropout(),
            self.layer_init(nn.Linear(256, 512)),
            nn.ReLU(),
            self.layer_init(nn.Linear(512, 256)),
            nn.ReLU(),
        )

        # Two sets of heads: first num_branches for agent 0, next num_branches for agent 1
        self.actor_heads = nn.ModuleList([
            self.layer_init(nn.Linear(256, n), std=0.01)
            for n in list(action_branches) * 2
        ])

        # Centralized critic takes the concatenated observations of both teammates
        self.critic_network = nn.Sequential(
            self.layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
        )
        self.critic = self.layer_init(nn.Linear(256, 1), std=1)

    def get_value(self, team_obs):
        """
        Args:
            team_obs : (batch, obs_dim * 2) — both teammates' obs concatenated
        Returns:
            value : (batch, 1)
        """
        hidden = self.shared_network(team_obs)
        return self.critic(self.critic_network(hidden))

    def get_action_and_value(self, team_obs, action=None):
        """
        Args:
            team_obs : (batch, obs_dim * 2)      — both teammates' obs concatenated
            action   : (batch, num_branches * 2) — joint action for both agents, optional.
                       First num_branches columns = agent 0, next num_branches = agent 1.
        Returns:
            action   : (batch, num_branches * 2)
            log_prob : (batch,)   — sum of log-probs across all branches for both agents
            entropy  : (batch,)   — sum of entropies across all branches for both agents
            value    : (batch, 1)
        """
        hidden = self.shared_network(team_obs)
        dists = [Categorical(logits=head(hidden)) for head in self.actor_heads]

        if action is None:
            action = torch.stack([d.sample() for d in dists], dim=-1)

        log_prob = sum(d.log_prob(action[:, i]) for i, d in enumerate(dists))
        entropy = sum(d.entropy() for d in dists)
        value = self.critic(self.critic_network(hidden))

        return action, log_prob, entropy, value

    def layer_init(self, layer, std=np.sqrt(2), bias_const=0.0):
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer
