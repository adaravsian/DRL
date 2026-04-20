import copy
import os
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

import soccer_twos

from networks import Agent
from eval_vs_ceia import CeiaTeamAgent, run_eval


TEAM0 = [0, 1]
TEAM1 = [2, 3]

GOAL = np.array([15.0, 0.0], dtype=np.float32)
SHAPING_ALPHA = 0.1
BALL_APPROACH_ALPHA = 0.03
BALL_ADVANCE_ALPHA = 0.02


@dataclass
class Config:
    exp_name: str = "soccer_mappo_parallel"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    render: bool = False

    _base_worker_id = random.randint(2, 40)  # envs get worker_ids base, base+1, ..., base+num_envs-1
    num_envs: int = 4

    # Architecture
    shared: bool = True
    hidden_size: int = 1024

    # Logging / saving
    track: bool = False
    wandb_project_name: str = "soccer-twos-mappo"
    wandb_entity: str = None
    save_model: bool = True
    save_model_freq: int = 100

    # Training schedule
    learning_rate: float = 1e-4
    adam_eps: float = 1e-5
    num_episodes: int = 10000
    episode_length: int = 1000
    sampling_horizon: int = 1024       # steps per env per update; total = sampling_horizon * num_envs
    time_scale: float = 20.0
    anneal_lr: bool = True

    # PPO hyperparameters
    gamma: float = 0.99
    gae_lambda: float = 0.95
    seq_len: int = 128                 # BPTT sequence length
    num_minibatches: int = 4           # must divide (sampling_horizon // seq_len) * num_envs
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.02

    # Self-play
    self_play_update_interval: int = 20

    # Evaluation
    eval_freq: int = 50
    num_eval_games: int = 20


def main(args: Config):
    n_envs = args.num_envs
    base_wid = args._base_worker_id
    seq_len = args.seq_len
    run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"

    if args.track:
        import wandb
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            save_code=True,
        )

    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    _run_dir = f"runs/{run_name}"
    os.makedirs(_run_dir, exist_ok=True)
    _here = os.path.dirname(os.path.abspath(__file__))
    for _src in ("networks.py", "train_mappo_parallel.py"):
        shutil.copy(os.path.join(_here, _src), os.path.join(_run_dir, _src))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print("device:", device)
    print(f"num_envs={n_envs}  worker_ids={base_wid}..{base_wid + n_envs - 1}")

    # -------------------------------------------------------------------------
    # Environments
    # -------------------------------------------------------------------------
    print("Creating environments...")
    envs = [
        soccer_twos.make(render=args.render, worker_id=base_wid + i, time_scale=args.time_scale)
        for i in range(n_envs)
    ]
    obs_dim = envs[0].observation_space.shape[0]
    action_branches = list(envs[0].action_space.nvec)
    num_branches = len(action_branches)
    print(f"obs_dim={obs_dim}, action_branches={action_branches}")

    # -------------------------------------------------------------------------
    # CEIA baseline (uses envs[0] for eval)
    # -------------------------------------------------------------------------
    print("Loading CEIA baseline agent...")
    ceia_agent = CeiaTeamAgent(device=device)
    print("CEIA baseline agent loaded.")

    # -------------------------------------------------------------------------
    # Agents
    # -------------------------------------------------------------------------
    team0_agent = Agent(obs_dim, action_branches, hidden_size=args.hidden_size, shared=args.shared).to(device)
    team1_agent = Agent(obs_dim, action_branches, hidden_size=args.hidden_size, shared=args.shared).to(device)
    team1_agent.load_state_dict(copy.deepcopy(team0_agent.state_dict()))
    for p in team1_agent.parameters():
        p.requires_grad_(False)

    optimizer = optim.Adam(team0_agent.parameters(), lr=args.learning_rate, eps=args.adam_eps)

    # -------------------------------------------------------------------------
    # Rollout storage — (sampling_horizon, n_envs, ...)
    # -------------------------------------------------------------------------
    hidden_size = team0_agent.hidden_size
    team_obs = torch.zeros((args.sampling_horizon, n_envs, obs_dim * 2)).to(device)
    actions  = torch.zeros((args.sampling_horizon, n_envs, num_branches * 2), dtype=torch.long).to(device)
    logprobs = torch.zeros((args.sampling_horizon, n_envs)).to(device)
    rewards  = torch.zeros((args.sampling_horizon, n_envs)).to(device)
    dones    = torch.zeros((args.sampling_horizon, n_envs)).to(device)
    values   = torch.zeros((args.sampling_horizon, n_envs)).to(device)

    # LSTM states at each step for BPTT — shape (sampling_horizon, n_envs, hidden_size)
    lstm_h_actor_buf  = torch.zeros((args.sampling_horizon, n_envs, hidden_size)).to(device)
    lstm_c_actor_buf  = torch.zeros((args.sampling_horizon, n_envs, hidden_size)).to(device)
    lstm_h_critic_buf = torch.zeros((args.sampling_horizon, n_envs, hidden_size)).to(device)
    lstm_c_critic_buf = torch.zeros((args.sampling_horizon, n_envs, hidden_size)).to(device)

    # -------------------------------------------------------------------------
    # Sequence bookkeeping for BPTT
    # -------------------------------------------------------------------------
    assert args.sampling_horizon % seq_len == 0, "sampling_horizon must be divisible by seq_len"
    n_seqs_per_env = args.sampling_horizon // seq_len
    total_seqs = n_envs * n_seqs_per_env
    assert total_seqs % args.num_minibatches == 0, "total sequences must be divisible by num_minibatches"
    seq_minibatch_size = total_seqs // args.num_minibatches
    all_seq_pairs = [(e, s) for e in range(n_envs) for s in range(n_seqs_per_env)]

    # -------------------------------------------------------------------------
    # Initial reset
    # -------------------------------------------------------------------------
    raw_obs_list = [env.reset() for env in envs]
    # next_obs[e]: (4, obs_dim) — all 4 agents in env e
    next_obs = [
        torch.FloatTensor(np.array([ro[i] for i in range(4)])).to(device)
        for ro in raw_obs_list
    ]
    next_done = torch.zeros(n_envs).to(device)

    # LSTM states — batch_size = n_envs
    next_lstm_state0 = team0_agent.get_initial_state(batch_size=n_envs, device=device)
    next_lstm_state1 = team1_agent.get_initial_state(batch_size=n_envs, device=device)

    prev_ball_to_goal    = [None] * n_envs
    prev_team0_ball_dist = [None] * n_envs
    prev_ball_x          = [None] * n_envs

    episode_rewards            = [torch.zeros(4).to(device) for _ in range(n_envs)]
    episode_team0_shaped_reward = [0.0] * n_envs
    n_wins   = [0] * n_envs
    n_draws  = [0] * n_envs
    n_losses = [0] * n_envs

    num_policy_updates_per_ep = max(1, args.episode_length // args.sampling_horizon)
    num_policy_updates_total  = args.num_episodes * num_policy_updates_per_ep
    num_updates_for_this_ep   = 0
    current_episode = 1
    episode_step    = 0
    episode_start_time = time.time()

    executor = ThreadPoolExecutor(max_workers=n_envs)

    for update in range(1, num_policy_updates_total + 1):
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_policy_updates_total
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        update_start = time.perf_counter()
        start_step = episode_step

        # ---------------------------------------------------------------------
        # Rollout collection
        # ---------------------------------------------------------------------
        for step in range(args.sampling_horizon):
            # Build batched team obs — one row per env
            t0_obs = torch.stack([
                torch.cat([next_obs[e][0], next_obs[e][1]]) for e in range(n_envs)
            ])  # (n_envs, obs_dim*2)
            t1_obs = torch.stack([
                torch.cat([next_obs[e][2], next_obs[e][3]]) for e in range(n_envs)
            ])

            team_obs[step] = t0_obs
            dones[step]    = next_done

            # Store LSTM states for BPTT
            (h_a, c_a), (h_c, c_c) = next_lstm_state0
            lstm_h_actor_buf[step]  = h_a.squeeze(0)   # (n_envs, hidden_size)
            lstm_c_actor_buf[step]  = c_a.squeeze(0)
            lstm_h_critic_buf[step] = h_c.squeeze(0)
            lstm_c_critic_buf[step] = c_c.squeeze(0)

            with torch.no_grad():
                action, logprob, _, value, next_lstm_state0 = team0_agent.get_action_and_value(
                    t0_obs, next_lstm_state0, next_done
                )
                values[step] = value.squeeze(-1)    # (n_envs,)
            actions[step]  = action                 # (n_envs, num_branches*2)
            logprobs[step] = logprob                # (n_envs,)

            with torch.no_grad():
                action1, _, _, _, next_lstm_state1 = team1_agent.get_action_and_value(
                    t1_obs, next_lstm_state1, next_done
                )

            # Build per-env action dicts and step in parallel
            env_actions = [
                {
                    0: action[e, :num_branches].cpu().numpy(),
                    1: action[e, num_branches:].cpu().numpy(),
                    2: action1[e, :num_branches].cpu().numpy(),
                    3: action1[e, num_branches:].cpu().numpy(),
                }
                for e in range(n_envs)
            ]
            futures = [executor.submit(envs[e].step, env_actions[e]) for e in range(n_envs)]
            results = [f.result() for f in futures]

            # Process per-env results
            for e, (raw_obs_e, raw_reward_e, raw_done_e, info_e) in enumerate(results):
                team0_positions = [info_e[i]["player_info"]["position"] for i in TEAM0]
                ball_pos = info_e[0]["ball_info"]["position"]
                ball_to_goal     = np.linalg.norm(ball_pos - GOAL)
                team0_ball_dist  = float(np.mean([
                    np.linalg.norm(p - ball_pos) for p in team0_positions
                ]))
                ball_x = float(ball_pos[0])

                progress_reward = (
                    0.0 if prev_ball_to_goal[e] is None
                    else float(np.clip(SHAPING_ALPHA * (prev_ball_to_goal[e] - ball_to_goal), -0.05, 0.05))
                )
                approach_reward = (
                    0.0 if prev_team0_ball_dist[e] is None
                    else float(np.clip(BALL_APPROACH_ALPHA * (prev_team0_ball_dist[e] - team0_ball_dist), -0.02, 0.02))
                )
                advance_reward = (
                    0.0 if prev_ball_x[e] is None
                    else float(np.clip(BALL_ADVANCE_ALPHA * (ball_x - prev_ball_x[e]), -0.02, 0.02))
                )

                prev_ball_to_goal[e]    = ball_to_goal
                prev_team0_ball_dist[e] = team0_ball_dist
                prev_ball_x[e]          = ball_x

                team_env_reward = float(sum(raw_reward_e[i] for i in TEAM0))
                shaped_reward   = team_env_reward + progress_reward + approach_reward + advance_reward
                rewards[step, e] = shaped_reward
                episode_team0_shaped_reward[e] += shaped_reward

                next_obs[e]  = torch.FloatTensor(np.array([raw_obs_e[i] for i in range(4)])).to(device)
                next_done[e] = float(raw_done_e["__all__"])
                episode_rewards[e] += torch.FloatTensor([raw_reward_e[i] for i in range(4)]).to(device)

                if raw_done_e["__all__"]:
                    t0_ret = episode_rewards[e][TEAM0].sum().item()
                    t1_ret = episode_rewards[e][TEAM1].sum().item()
                    writer.add_scalar(f"match/env{e}_team0_return", t0_ret, update * args.sampling_horizon + step)
                    writer.add_scalar(f"match/env{e}_team1_return", t1_ret, update * args.sampling_horizon + step)

                    if t0_ret > 0:
                        n_wins[e] += 1
                    elif t0_ret < 0:
                        n_losses[e] += 1
                    else:
                        n_draws[e] += 1

                    episode_rewards[e]            = torch.zeros(4).to(device)
                    episode_team0_shaped_reward[e] = 0.0

                    raw_reset = envs[e].reset()
                    next_obs[e] = torch.FloatTensor(np.array([raw_reset[i] for i in range(4)])).to(device)
                    prev_ball_to_goal[e]    = None
                    prev_team0_ball_dist[e] = None
                    prev_ball_x[e]          = None
                    # LSTM state for env e is zeroed implicitly by done masking at the next step

            episode_step += 1

        rollout_time = time.perf_counter() - update_start
        end_step = episode_step - 1

        # ---------------------------------------------------------------------
        # Bootstrap value for GAE
        # ---------------------------------------------------------------------
        with torch.no_grad():
            next_t0_obs = torch.stack([
                torch.cat([next_obs[e][0], next_obs[e][1]]) for e in range(n_envs)
            ])
            next_value, _ = team0_agent.get_value(next_t0_obs, next_lstm_state0, next_done)
            next_value = next_value.squeeze(-1)  # (n_envs,)

            advantages  = torch.zeros_like(rewards).to(device)
            lastgaelam  = torch.zeros(n_envs).to(device)
            for t in reversed(range(args.sampling_horizon)):
                nextnonterminal = 1.0 - (next_done if t == args.sampling_horizon - 1 else dones[t + 1])
                nextvalues      = next_value if t == args.sampling_horizon - 1 else values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # ---------------------------------------------------------------------
        # PPO update with BPTT sequences
        # ---------------------------------------------------------------------
        optimize_start = time.perf_counter()
        clipfracs = []

        for epoch in range(args.update_epochs):
            random.shuffle(all_seq_pairs)

            for batch_start in range(0, total_seqs, seq_minibatch_size):
                mb_pairs = all_seq_pairs[batch_start : batch_start + seq_minibatch_size]

                # Gather sequences: (seq_minibatch_size, seq_len, ...)
                mb_obs = torch.stack([
                    team_obs[s * seq_len : (s + 1) * seq_len, e] for e, s in mb_pairs
                ])
                mb_dones = torch.stack([
                    dones[s * seq_len : (s + 1) * seq_len, e] for e, s in mb_pairs
                ])
                mb_act = torch.stack([
                    actions[s * seq_len : (s + 1) * seq_len, e] for e, s in mb_pairs
                ])

                # Starting LSTM states for these sequences
                mb_h_a = torch.stack([lstm_h_actor_buf[s * seq_len, e]  for e, s in mb_pairs]).unsqueeze(0)
                mb_c_a = torch.stack([lstm_c_actor_buf[s * seq_len, e]  for e, s in mb_pairs]).unsqueeze(0)
                mb_h_c = torch.stack([lstm_h_critic_buf[s * seq_len, e] for e, s in mb_pairs]).unsqueeze(0)
                mb_c_c = torch.stack([lstm_c_critic_buf[s * seq_len, e] for e, s in mb_pairs]).unsqueeze(0)
                mb_lstm = ((mb_h_a, mb_c_a), (mb_h_c, mb_c_c))

                _, newlogprob, entropy, newvalue, _ = team0_agent.get_action_and_value(
                    mb_obs, mb_lstm, mb_dones, mb_act
                )

                # Flatten: (seq_minibatch_size * seq_len,)
                newlogprob = newlogprob.view(-1)
                newvalue   = newvalue.view(-1)
                entropy    = entropy.view(-1)

                mb_old_logprobs = torch.stack([
                    logprobs[s * seq_len : (s + 1) * seq_len, e] for e, s in mb_pairs
                ]).view(-1)
                mb_advantages = torch.stack([
                    advantages[s * seq_len : (s + 1) * seq_len, e] for e, s in mb_pairs
                ]).view(-1)
                mb_returns = torch.stack([
                    returns[s * seq_len : (s + 1) * seq_len, e] for e, s in mb_pairs
                ]).view(-1)
                mb_old_values = torch.stack([
                    values[s * seq_len : (s + 1) * seq_len, e] for e, s in mb_pairs
                ]).view(-1)

                logratio = newlogprob - mb_old_logprobs
                ratio    = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl     = ((ratio - 1) - logratio).mean()
                    clipfracs    += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss  = torch.max(pg_loss1, pg_loss2).mean()

                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - mb_returns) ** 2
                    v_clipped = mb_old_values + torch.clamp(newvalue - mb_old_values, -args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max(v_loss_unclipped, (v_clipped - mb_returns) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - mb_returns) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(team0_agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        optimize_time = time.perf_counter() - optimize_start
        total_time    = time.perf_counter() - update_start
        steps_per_sec = (args.sampling_horizon * n_envs) / total_time

        y_pred, y_true = values.cpu().numpy().flatten(), returns.cpu().numpy().flatten()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # Self-play sync
        if update % args.self_play_update_interval == 0:
            team1_agent.load_state_dict(copy.deepcopy(team0_agent.state_dict()))
            print(f"[self-play] synced team1 at update {update}")

        # CEIA eval — uses envs[0]; resets it afterward
        if update % args.eval_freq == 0:
            print(f"[eval] running {args.num_eval_games} games vs CEIA...")
            eval_start = time.time()
            eval_wins, eval_draws, eval_losses = run_eval(
                team0_agent, ceia_agent, envs[0],
                args.num_eval_games, args.sampling_horizon, device, num_branches,
            )
            eval_duration = time.time() - eval_start
            eval_win_rate = eval_wins / args.num_eval_games
            writer.add_scalar("eval/wins_vs_ceia",     eval_wins,     update)
            writer.add_scalar("eval/draws_vs_ceia",    eval_draws,    update)
            writer.add_scalar("eval/losses_vs_ceia",   eval_losses,   update)
            writer.add_scalar("eval/win_rate_vs_ceia", eval_win_rate, update)
            writer.add_scalar("eval/duration_s",       eval_duration, update)
            print(f"[eval] W={eval_wins} D={eval_draws} L={eval_losses} win_rate={eval_win_rate:.2f} ({eval_duration:.1f}s)")

            # Reset env 0 and its LSTM state slice before resuming training
            raw_reset = envs[0].reset()
            next_obs[0] = torch.FloatTensor(np.array([raw_reset[i] for i in range(4)])).to(device)
            next_done[0] = 0.0
            prev_ball_to_goal[0] = prev_team0_ball_dist[0] = prev_ball_x[0] = None
            (h_a, c_a), (h_c, c_c) = next_lstm_state0
            h_a[:, 0, :].zero_(); c_a[:, 0, :].zero_()
            h_c[:, 0, :].zero_(); c_c[:, 0, :].zero_()

        print(
            f"update {update} | rollout={rollout_time:.2f}s  optimize={optimize_time:.2f}s  "
            f"steps/s={steps_per_sec:.0f}"
        )

        num_updates_for_this_ep += 1
        if num_updates_for_this_ep == num_policy_updates_per_ep:
            writer.add_scalar("charts/learning_rate",       optimizer.param_groups[0]["lr"], current_episode)
            writer.add_scalar("losses/value_loss",          v_loss.item(),                   current_episode)
            writer.add_scalar("losses/policy_loss",         pg_loss.item(),                  current_episode)
            writer.add_scalar("losses/entropy",             entropy_loss.item(),             current_episode)
            writer.add_scalar("losses/old_approx_kl",       old_approx_kl.item(),            current_episode)
            writer.add_scalar("losses/approx_kl",           approx_kl.item(),                current_episode)
            writer.add_scalar("losses/clipfrac",            np.mean(clipfracs),              current_episode)
            writer.add_scalar("losses/explained_variance",  explained_var,                   current_episode)
            writer.add_scalar("timing/rollout_s",           rollout_time,                    current_episode)
            writer.add_scalar("timing/optimize_s",          optimize_time,                   current_episode)
            writer.add_scalar("timing/steps_per_sec",       steps_per_sec,                   current_episode)
            writer.add_scalar("charts/total_wins",          sum(n_wins),                     current_episode)
            writer.add_scalar("charts/total_draws",         sum(n_draws),                    current_episode)
            writer.add_scalar("charts/total_losses",        sum(n_losses),                   current_episode)
            writer.add_scalar("charts/episode",             current_episode,                 current_episode)

            duration = time.time() - episode_start_time
            writer.add_scalar("charts/duration", duration, current_episode)

            print(f"Finished episode {current_episode} | W={sum(n_wins)} D={sum(n_draws)} L={sum(n_losses)}")
            print("*******************************")

            if args.save_model and current_episode % args.save_model_freq == 0:
                os.makedirs(f"./models_{run_name}", exist_ok=True)
                torch.save(
                    team0_agent.state_dict(),
                    f"./models_{run_name}/agent_{current_episode}.pth",
                )
                print("model saved")

            n_wins   = [0] * n_envs
            n_draws  = [0] * n_envs
            n_losses = [0] * n_envs
            episode_start_time = time.time()
            current_episode += 1
            num_updates_for_this_ep = 0

    executor.shutdown()
    for env in envs:
        env.close()
    writer.close()


if __name__ == "__main__":
    args = Config()
    main(args)
