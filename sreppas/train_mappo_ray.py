"""
train_mappo_ray.py — MAPPO for Soccer-Twos via Ray RLlib PPO.

Agents 0, 1  →  "team0" policy  (trained with PPO)
Agents 2, 3  →  "team1" policy  (frozen self-play copy, periodically synced from team0)

Key differences from train_mappo.py:
  - RLlib handles rollout collection, GAE, PPO update — no hand-rolled loops
  - Each agent receives its own 336-dim observation (not concatenated team obs)
  - Parameter sharing within a team is implicit: both team members use the same policy
  - RLlib's built-in LSTM support replaces our manual BPTT
"""

import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from gymnasium import spaces

import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.policy.policy import PolicySpec

import soccer_twos
from eval_vs_ceia import CeiaTeamAgent


# ---------------------------------------------------------------------------
# Constants — identical to train_mappo.py
# ---------------------------------------------------------------------------
TEAM0 = [0, 1]
TEAM1 = [2, 3]

GOAL               = np.array([15.0, 0.0], dtype=np.float32)
SHAPING_ALPHA      = 0.1
BALL_APPROACH_ALPHA = 0.03
BALL_ADVANCE_ALPHA  = 0.02
REWARD_SCALE        = 0.01

OBS_DIM         = 336
ACTION_BRANCHES = [3, 3, 3]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    exp_name: str = "soccer_mappo_ray"
    seed:     int = 1
    cuda:    bool = True
    render:  bool = False

    # RLlib parallelism — set num_rollout_workers=0 to collect rollouts locally
    num_rollout_workers:   int = 2
    num_envs_per_worker:   int = 1

    # Architecture (RLlib built-in LSTM)
    use_lstm:         bool = True
    lstm_cell_size:    int = 512
    max_seq_len:       int = 20            # BPTT truncation length inside RLlib
    fcnet_hiddens:    list = field(default_factory=lambda: [256, 512, 512])
    fcnet_activation:  str = "relu"
    vf_share_layers:  bool = True          # True → shared encoder (like shared=True in networks.py)

    # Training schedule
    learning_rate:           float = 2.5e-4
    num_iterations:            int = 10_000   # total calls to algo.train()
    rollout_fragment_length:   int = 512      # steps per rollout worker per iteration
    train_batch_size:          int = 4096     # total steps per PPO update

    # PPO hyperparameters
    gamma:              float = 0.99
    lambda_:            float = 0.95
    num_sgd_iter:         int = 4
    sgd_minibatch_size:   int = 256
    clip_param:         float = 0.2
    entropy_coeff:      float = 0.005
    vf_loss_coeff:      float = 1.0
    grad_clip:          float = 0.5
    kl_target:          float = 0.02

    # Self-play: sync team1 ← team0 every N iterations
    self_play_update_interval: int = 100

    # Evaluation vs CEIA baseline
    eval_freq:      int = 50
    num_eval_games: int = 100
    eval_horizon:   int = 1024     # max steps per eval game before counting as draw

    # Logging / saving
    save_model_freq: int = 100
    track:          bool = False
    wandb_project:   str = "soccer-twos-mappo-ray"


# ---------------------------------------------------------------------------
# Multi-agent environment wrapper
# ---------------------------------------------------------------------------
class SoccerTwosMAEnv(MultiAgentEnv):
    """
    RLlib MultiAgentEnv wrapper around soccer_twos.

    Each of the four agents gets its own 336-dim observation.
    Shaped rewards (ball progress / approach / advance) are applied to team0.
    The RLlib worker index is used to give each soccer_twos process a unique port.
    """

    metadata = {}

    def __init__(self, env_config=None):
        super().__init__()
        env_config = env_config or {}

        # RLlib injects worker_index into EnvContext automatically
        worker_index   = getattr(env_config, "worker_index", env_config.get("worker_index", 0))
        render         = env_config.get("render", False)
        base_worker_id = env_config.get("base_worker_id", 5)

        self.worker_id = base_worker_id + worker_index
        self._env = soccer_twos.make(render=render, worker_id=self.worker_id)

        obs_space    = spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)
        action_space = spaces.MultiDiscrete(ACTION_BRANCHES)

        self.observation_space = obs_space
        self.action_space      = action_space
        self._agent_ids        = set(range(4))

        # Reward-shaping state — cleared at each episode reset
        self._prev_ball_to_goal    = None
        self._prev_team0_ball_dist = None
        self._prev_ball_x          = None

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        raw_obs = self._env.reset()
        self._prev_ball_to_goal    = None
        self._prev_team0_ball_dist = None
        self._prev_ball_x          = None
        return {i: raw_obs[i] for i in range(4)}, {}

    # ------------------------------------------------------------------
    def step(self, action_dict):
        env_action = {}
        for i in range(4):
            a = action_dict.get(i, np.zeros(len(ACTION_BRANCHES), dtype=np.int64))
            env_action[i] = np.asarray(a, dtype=np.int64)

        raw_obs, raw_reward, raw_done, info = self._env.step(env_action)

        # --- Shaped rewards (mirrors train_mappo.py) ---
        team0_positions = [info[i]["player_info"]["position"] for i in TEAM0]
        ball_pos        = info[0]["ball_info"]["position"]
        ball_to_goal    = float(np.linalg.norm(ball_pos - GOAL))
        team0_ball_dist = float(np.mean([np.linalg.norm(p - ball_pos) for p in team0_positions]))
        ball_x          = float(ball_pos[0])

        if self._prev_ball_to_goal is None:
            progress_reward = approach_reward = advance_reward = 0.0
        else:
            progress_reward = float(np.clip(
                SHAPING_ALPHA * (self._prev_ball_to_goal - ball_to_goal), -0.05, 0.05))
            approach_reward = float(np.clip(
                BALL_APPROACH_ALPHA * (self._prev_team0_ball_dist - team0_ball_dist), -0.02, 0.02))
            advance_reward  = float(np.clip(
                BALL_ADVANCE_ALPHA * (ball_x - self._prev_ball_x), -0.02, 0.02))

        self._prev_ball_to_goal    = ball_to_goal
        self._prev_team0_ball_dist = team0_ball_dist
        self._prev_ball_x          = ball_x

        done_all = bool(raw_done.get("__all__", False))

        team_env_reward = float(sum(raw_reward[i] for i in TEAM0))
        team0_shaped    = (team_env_reward + progress_reward + approach_reward + advance_reward) * REWARD_SCALE
        team1_raw       = float(sum(raw_reward[i] for i in TEAM1)) * REWARD_SCALE

        # Split equally within each team
        rewards = {
            0: team0_shaped / 2,
            1: team0_shaped / 2,
            2: team1_raw / 2,
            3: team1_raw / 2,
        }
        obs        = {i: raw_obs[i] for i in range(4)}
        terminated = {i: done_all for i in range(4)}
        terminated["__all__"] = done_all
        truncated  = {i: False for i in range(4)}
        truncated["__all__"] = False

        if done_all:
            self._prev_ball_to_goal    = None
            self._prev_team0_ball_dist = None
            self._prev_ball_x          = None

        return obs, rewards, terminated, truncated, {i: {} for i in range(4)}

    def close(self):
        self._env.close()


# ---------------------------------------------------------------------------
# CEIA evaluation using the RLlib Algorithm
# ---------------------------------------------------------------------------
def run_eval_rllib(algo, ceia_agent, n_games, eval_horizon, eval_worker_id):
    """
    Run n_games evaluation games of team0 (RLlib policy) vs the CEIA baseline.

    We spin up a dedicated eval env so training workers are unaffected.
    Each game ends on a goal or after eval_horizon steps (draw).
    Returns (wins, draws, losses) from team0's perspective.
    """
    eval_env = SoccerTwosMAEnv({"worker_index": 0, "base_worker_id": eval_worker_id})
    policy   = algo.get_policy("team0")

    wins = draws = losses = 0

    for _ in range(n_games):
        obs_dict, _ = eval_env.reset()
        # Separate LSTM state per team0 agent (list of numpy arrays)
        lstm_states = {i: policy.get_initial_state() for i in TEAM0}
        result = "draw"

        for _ in range(eval_horizon):
            actions = {}

            # Team0 uses the trained RLlib policy
            for i in TEAM0:
                action, lstm_states[i], _ = algo.compute_single_action(
                    obs_dict[i],
                    state=lstm_states[i],
                    policy_id="team0",
                    explore=False,
                )
                actions[i] = action

            # CEIA controls team1 (pass obs under IDs 0,1 — CEIA doesn't care about IDs)
            ceia_raw = ceia_agent.act({0: obs_dict[2], 1: obs_dict[3]})
            actions[2] = ceia_raw[0]
            actions[3] = ceia_raw[1]

            obs_dict, reward_dict, terminated, _, _ = eval_env.step(actions)

            if terminated.get("__all__", False):
                team0_reward = reward_dict.get(0, 0.0) + reward_dict.get(1, 0.0)
                result = "win" if team0_reward > 0 else "loss"
                break

        if result == "win":    wins   += 1
        elif result == "loss": losses += 1
        else:                  draws  += 1

    eval_env.close()
    return wins, draws, losses


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(args: Config):
    run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"
    print(f"Run: {run_name}")

    if args.track:
        import wandb
        wandb.init(
            project=args.wandb_project,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device_str = "cuda" if (args.cuda and torch.cuda.is_available()) else "cpu"
    print(f"device: {device_str}")

    # Unique base port for all soccer_twos processes spawned by this run.
    # Training workers use base_worker_id + RLlib worker_index (0 = local, 1+ = remote).
    # Eval env uses eval_worker_id (separate range).
    base_worker_id = random.randint(5, 40)
    eval_worker_id = base_worker_id + 50   # well outside training worker range

    # --- CEIA baseline (CPU, no Ray required) ---
    print("Loading CEIA baseline agent...")
    ceia_agent = CeiaTeamAgent(device=torch.device("cpu"))
    print("CEIA baseline agent loaded.")

    # --- Ray init ---
    ray.init(ignore_reinit_error=True)

    # --- Policy specs: obs Box(336,), action MultiDiscrete([3,3,3]) ---
    obs_space    = spaces.Box(low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32)
    action_space = spaces.MultiDiscrete(ACTION_BRANCHES)
    policy_spec  = PolicySpec(observation_space=obs_space, action_space=action_space)

    # --- RLlib PPO config ---
    config = (
        PPOConfig()
        .environment(
            SoccerTwosMAEnv,
            env_config={
                "render":         args.render,
                "base_worker_id": base_worker_id,
            },
        )
        .framework("torch")
        .multi_agent(
            policies={
                "team0": policy_spec,
                "team1": policy_spec,
            },
            policy_mapping_fn=lambda agent_id, episode, worker, **kwargs:
                "team0" if agent_id in TEAM0 else "team1",
            policies_to_train=["team0"],   # team1 is frozen; we sync it manually
        )
        .training(
            lr=args.learning_rate,
            gamma=args.gamma,
            lambda_=args.lambda_,
            clip_param=args.clip_param,
            entropy_coeff=args.entropy_coeff,
            vf_loss_coeff=args.vf_loss_coeff,
            grad_clip=args.grad_clip,
            kl_target=args.kl_target,
            num_sgd_iter=args.num_sgd_iter,
            sgd_minibatch_size=args.sgd_minibatch_size,
            train_batch_size=args.train_batch_size,
            model={
                "use_lstm":         args.use_lstm,
                "lstm_cell_size":   args.lstm_cell_size,
                "max_seq_len":      args.max_seq_len,
                "fcnet_hiddens":    args.fcnet_hiddens,
                "fcnet_activation": args.fcnet_activation,
                "vf_share_layers":  args.vf_share_layers,
            },
        )
        .rollouts(
            num_rollout_workers=args.num_rollout_workers,
            num_envs_per_worker=args.num_envs_per_worker,
            rollout_fragment_length=args.rollout_fragment_length,
        )
        .resources(
            num_gpus=1 if device_str == "cuda" else 0,
        )
        .debugging(
            seed=args.seed,
            log_level="WARN",
        )
    )

    algo = config.build()

    # --- TensorBoard ---
    from torch.utils.tensorboard import SummaryWriter
    os.makedirs(f"runs/{run_name}", exist_ok=True)
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
    )

    # --- Training loop ---
    for iteration in range(1, args.num_iterations + 1):
        result = algo.train()

        # --- Extract scalar metrics ---
        # RLlib 2.x nests results under "env_runners" or "sampler_results"
        sampler = result.get("sampler_results", result)
        mean_reward      = sampler.get("episode_reward_mean",  float("nan"))
        eps_this_iter    = sampler.get("episodes_this_iter",   0)
        eps_len_mean     = sampler.get("episode_len_mean",     float("nan"))

        learner_info     = result.get("info", {}).get("learner", {})
        team0_stats      = learner_info.get("team0", {}).get("learner_stats", {})
        pg_loss          = team0_stats.get("policy_loss",  float("nan"))
        v_loss           = team0_stats.get("vf_loss",      float("nan"))
        entropy          = team0_stats.get("entropy",      float("nan"))
        approx_kl        = team0_stats.get("mean_kl_loss", float("nan"))

        # --- TensorBoard ---
        writer.add_scalar("charts/mean_episode_reward", mean_reward,   iteration)
        writer.add_scalar("charts/episode_len_mean",    eps_len_mean,  iteration)
        writer.add_scalar("charts/episodes_this_iter",  eps_this_iter, iteration)
        writer.add_scalar("losses/policy_loss",         pg_loss,       iteration)
        writer.add_scalar("losses/value_loss",          v_loss,        iteration)
        writer.add_scalar("losses/entropy",             entropy,       iteration)
        writer.add_scalar("losses/approx_kl",           approx_kl,     iteration)

        print(
            f"[iter {iteration:5d}]  "
            f"reward={mean_reward:8.4f}  "
            f"pg={pg_loss:7.4f}  vf={v_loss:7.4f}  ent={entropy:6.4f}  "
            f"eps={eps_this_iter}"
        )

        # --- Self-play sync: team1 ← team0 ---
        if iteration % args.self_play_update_interval == 0:
            team0_weights = algo.get_policy("team0").get_weights()
            algo.set_weights({"team1": team0_weights})
            print(f"[self-play] synced team1 ← team0 at iteration {iteration}")

        # --- CEIA evaluation ---
        if iteration % args.eval_freq == 0:
            print(f"[eval] running {args.num_eval_games} games vs CEIA baseline...")
            eval_start = time.time()
            eval_wins, eval_draws, eval_losses = run_eval_rllib(
                algo, ceia_agent,
                args.num_eval_games, args.eval_horizon, eval_worker_id,
            )
            eval_dur = time.time() - eval_start
            win_rate = eval_wins / args.num_eval_games

            writer.add_scalar("eval/wins_vs_ceia",     eval_wins,   iteration)
            writer.add_scalar("eval/draws_vs_ceia",    eval_draws,  iteration)
            writer.add_scalar("eval/losses_vs_ceia",   eval_losses, iteration)
            writer.add_scalar("eval/win_rate_vs_ceia", win_rate,    iteration)
            writer.add_scalar("eval/duration_s",       eval_dur,    iteration)
            print(
                f"[eval] iter {iteration}  |  "
                f"W={eval_wins}  D={eval_draws}  L={eval_losses}  "
                f"win_rate={win_rate:.2f}  ({eval_dur:.1f}s)"
            )

        # --- Checkpoint ---
        if iteration % args.save_model_freq == 0:
            ckpt_dir = f"./models_{run_name}"
            os.makedirs(ckpt_dir, exist_ok=True)
            checkpoint_path = algo.save(ckpt_dir)
            print(f"[save] checkpoint → {checkpoint_path}")

    algo.stop()
    writer.close()
    ray.shutdown()
    print("Done.")


if __name__ == "__main__":
    args = Config()
    main(args)
