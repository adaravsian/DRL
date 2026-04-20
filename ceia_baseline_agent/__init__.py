"""
Expose the CEIA baseline agent without importing Ray (avoids np.bool8 breakage
on NumPy >=1.24).  Weights are loaded directly from the RLlib checkpoint via a
custom Unpickler that stubs out all Ray/gym classes.
"""

import io
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
from soccer_twos import AgentInterface

_CHECKPOINT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "ray_results/PPO_selfplay_twos"
    "/PPO_Soccer_f475e_00000_0_2021-09-19_15-54-02"
    "/checkpoint_002449/checkpoint-2449",
)


class _Stub:
    def __init__(self, *a, **kw): pass
    def __setstate__(self, s): self.__dict__.update(s) if isinstance(s, dict) else None


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith(("ray.", "gym.", "gymnasium.")):
            return _Stub
        return super().find_class(module, name)


def _load_weights():
    with open(_CHECKPOINT_PATH, "rb") as f:
        data = pickle.load(f)
    worker = _SafeUnpickler(io.BytesIO(data["worker"])).load()
    return worker["state"]["default"]


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Linear(336, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
        )
        self.logits = nn.Linear(256, 9)

    def forward(self, x):
        return self.logits(self.hidden(x))


class RayAgent(AgentInterface):
    """CEIA PPO baseline loaded directly from the RLlib checkpoint (no Ray import)."""

    def __init__(self, env=None):
        super().__init__()
        self.net = _Net()
        w = _load_weights()
        self.net.load_state_dict({
            "hidden.0.weight": torch.tensor(np.array(w["_hidden_layers.0._model.0.weight"])),
            "hidden.0.bias":   torch.tensor(np.array(w["_hidden_layers.0._model.0.bias"])),
            "hidden.2.weight": torch.tensor(np.array(w["_hidden_layers.1._model.0.weight"])),
            "hidden.2.bias":   torch.tensor(np.array(w["_hidden_layers.1._model.0.bias"])),
            "logits.weight":   torch.tensor(np.array(w["_logits._model.0.weight"])),
            "logits.bias":     torch.tensor(np.array(w["_logits._model.0.bias"])),
        })
        self.net.eval()

    @torch.no_grad()
    def act(self, observation):
        actions = {}
        for player_id, obs in observation.items():
            logits = self.net(torch.FloatTensor(obs).unsqueeze(0)).squeeze(0)
            actions[player_id] = torch.stack([
                torch.distributions.Categorical(logits=logits[i*3:(i+1)*3]).sample()
                for i in range(3)
            ]).numpy()
        return actions
