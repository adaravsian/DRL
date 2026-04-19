import copy
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

import soccer_twos

from agent_architectures import Agent


TEAM0 = [0, 1]   # learner team
TEAM1 = [2, 3]   # opponent team (frozen self-play copy)
TEAM_SIZE = 2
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
    num_envs: int = 16          # number of parallel Unity environments

    # Logging / saving
    track: bool = False
    wandb_project_name: str = "soccer-twos-mappo"
    wandb_entity: str = None
    save_model: bool = True
    save_model_freq: int = 100

    # Training schedule (same structure as train_mappo.py)
    learning_rate: float = 2.5e-4
    adam_eps: float = 1e-5
    num_episodes: int = 10000
    episode_length: int = 1000
    sampling_horizon: int = 1024
    anneal_lr: bool = True

    # PPO hyperparameters
    gamma: float = 0.99
    gae_lambda: float = 0.95
    minibatch_size: int = 256
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.02

    # Self-play: sync opponent weights every N policy updates
    selfplay_update_interval: int = 100


def main(args: Config):
    num_envs = args.num_envs
    num_agents = num_envs * TEAM_SIZE   # total team0 agent slots across all envs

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

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print("device:", device)

    # -------------------------------------------------------------------------
    # Environments — one Unity process per env, staggered worker_id for port
    # -------------------------------------------------------------------------
    envs = [soccer_twos.make(render=args.render, worker_id=i) for i in range(num_envs)]
    obs_dim = envs[0].observation_space.shape[0]
    action_branches = list(envs[0].action_space.nvec)
    print(f"num_envs={num_envs}, obs_dim={obs_dim}, action_branches={action_branches}")

    # -------------------------------------------------------------------------
    # Agents — one shared network per team; team1 is frozen self-play copy
    # -------------------------------------------------------------------------
    team0_agent = Agent(obs_dim, action_branches).to(device)
    team1_agent = Agent(obs_dim, action_branches).to(device)
    team1_agent.load_state_dict(copy.deepcopy(team0_agent.state_dict()))
    for p in team1_agent.parameters():
        p.requires_grad_(False)

    optimizer = optim.Adam(team0_agent.parameters(), lr=args.learning_rate, eps=args.adam_eps)

    # -------------------------------------------------------------------------
    # Rollout storage — (sampling_horizon, num_envs, ...)
    # network runs once per env per step; joint actions cover both agents
    # -------------------------------------------------------------------------
    num_branches = len(action_branches)
    team_obs = torch.zeros((args.sampling_horizon, num_envs, obs_dim * 2)).to(device)
    actions  = torch.zeros((args.sampling_horizon, num_envs, num_branches * 2), dtype=torch.long).to(device)
    logprobs = torch.zeros((args.sampling_horizon, num_envs)).to(device)
    rewards  = torch.zeros((args.sampling_horizon, num_envs)).to(device)
    dones    = torch.zeros((args.sampling_horizon, num_envs)).to(device)
    values   = torch.zeros((args.sampling_horizon, num_envs)).to(device)

    # -------------------------------------------------------------------------
    # Per-env state
    # next_obs_all[e]: (4, obs_dim) tensor for all 4 agents in env e
    # next_done_all:   (num_agents,) done flag for each team0 agent slot
    # -------------------------------------------------------------------------
    raw_obs_list = [env.reset() for env in envs]
    next_obs_all = [
        torch.FloatTensor(np.array([ro[i] for i in range(4)])).to(device)
        for ro in raw_obs_list
    ]
    next_done_all = torch.zeros(num_envs).to(device)
    episode_rewards = [torch.zeros(4).to(device) for _ in range(num_envs)]
    episode_team0_shaped_rewards = np.zeros(num_envs, dtype=np.float32)
    prev_ball_to_goal = [None for _ in range(num_envs)]
    prev_team0_ball_dist = [None for _ in range(num_envs)]
    prev_ball_x = [None for _ in range(num_envs)]

    num_policy_updates_per_ep = max(1, args.episode_length // args.sampling_horizon)
    num_policy_updates_total  = args.num_episodes * num_policy_updates_per_ep

    num_updates_for_this_ep = 0
    current_episode = 1
    episode_step = 0
    start_time = time.time()

    # Thread pool — threads overlap on Unity socket I/O, releasing the GIL
    executor = ThreadPoolExecutor(max_workers=num_envs)

    for update in range(1, num_policy_updates_total + 1):
        update_wall_start = time.perf_counter()
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_policy_updates_total
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        start_step = episode_step
        rollout_wall_start = time.perf_counter()
        for step in range(args.sampling_horizon):
            # Build batched team obs — one per env (GPU, sequential — fast)
            t0_team_parts = []
            t1_team_parts = []
            for e in range(num_envs):
                t0_team_parts.append(torch.cat([next_obs_all[e][0], next_obs_all[e][1]]).unsqueeze(0))
                t1_team_parts.append(torch.cat([next_obs_all[e][2], next_obs_all[e][3]]).unsqueeze(0))

            all_t0_team = torch.cat(t0_team_parts, dim=0)   # (num_envs, obs_dim*2)
            all_t1_team = torch.cat(t1_team_parts, dim=0)

            team_obs[step] = all_t0_team
            dones[step]    = next_done_all

            with torch.no_grad():
                action, logprob, _, value = team0_agent.get_action_and_value(all_t0_team)
                values[step] = value.flatten()
            actions[step]  = action
            logprobs[step] = logprob

            with torch.no_grad():
                action1, _, _, _ = team1_agent.get_action_and_value(all_t1_team)

            # Build per-env action dicts — split joint action at num_branches
            env_actions = []
            for e in range(num_envs):
                env_actions.append({
                    0: action[e, :num_branches].cpu().numpy(),
                    1: action[e, num_branches:].cpu().numpy(),
                    2: action1[e, :num_branches].cpu().numpy(),
                    3: action1[e, num_branches:].cpu().numpy(),
                })

            # Step all envs in parallel — threads block on Unity socket I/O
            futures = [executor.submit(envs[e].step, env_actions[e]) for e in range(num_envs)]
            results = [f.result() for f in futures]

            # Collect results
            for e, (raw_obs_e, raw_reward_e, raw_done_e, info_e) in enumerate(results):
                team0_positions = [info_e[i]["player_info"]["position"] for i in TEAM0]
                ball_pos = info_e[0]["ball_info"]["position"]
                ball_to_goal = np.linalg.norm(ball_pos - GOAL)
                team0_ball_dist = float(
                    np.mean([np.linalg.norm(player_pos - ball_pos) for player_pos in team0_positions])
                )
                ball_x = float(ball_pos[0])

                if prev_ball_to_goal[e] is None:
                    progress_reward = 0.0
                else:
                    progress_reward = SHAPING_ALPHA * (prev_ball_to_goal[e] - ball_to_goal)
                    progress_reward = float(np.clip(progress_reward, -0.05, 0.05))

                if prev_team0_ball_dist[e] is None:
                    approach_reward = 0.0
                else:
                    approach_reward = BALL_APPROACH_ALPHA * (prev_team0_ball_dist[e] - team0_ball_dist)
                    approach_reward = float(np.clip(approach_reward, -0.02, 0.02))

                if prev_ball_x[e] is None:
                    advance_reward = 0.0
                else:
                    advance_reward = BALL_ADVANCE_ALPHA * (ball_x - prev_ball_x[e])
                    advance_reward = float(np.clip(advance_reward, -0.02, 0.02))

                prev_ball_to_goal[e] = ball_to_goal
                prev_team0_ball_dist[e] = team0_ball_dist
                prev_ball_x[e] = ball_x

                team_env_reward = float(sum(raw_reward_e[i] for i in TEAM0))
                shaped_reward = team_env_reward + progress_reward + approach_reward + advance_reward
                rewards[step, e] = shaped_reward
                episode_team0_shaped_rewards[e] += shaped_reward
                next_obs_all[e] = torch.FloatTensor(
                    np.array([raw_obs_e[i] for i in range(4)])
                ).to(device)
                next_done_all[e] = float(raw_done_e["__all__"])
                episode_rewards[e] += torch.FloatTensor(
                    [raw_reward_e[i] for i in range(4)]
                ).to(device)

                if raw_done_e["__all__"]:
                    # Log game-episode return for this env
                    writer.add_scalar(
                        f"charts/env{e}_team0_return",
                        episode_rewards[e][[0, 1]].sum().item(), update
                    )
                    writer.add_scalar(
                        f"charts/env{e}_team1_return",
                        episode_rewards[e][[2, 3]].sum().item(), update
                    )
                    writer.add_scalar(
                        f"charts/env{e}_team0_shaped_return",
                        float(episode_team0_shaped_rewards[e]), update
                    )
                    episode_rewards[e] = torch.zeros(4).to(device)
                    episode_team0_shaped_rewards[e] = 0.0
                    raw_reset = envs[e].reset()
                    next_obs_all[e] = torch.FloatTensor(
                        np.array([raw_reset[i] for i in range(4)])
                    ).to(device)
                    next_done_all[e] = 0.0
                    prev_ball_to_goal[e] = None
                    prev_team0_ball_dist[e] = None
                    prev_ball_x[e] = None

            episode_step += 1

        rollout_wall_time = time.perf_counter() - rollout_wall_start
        end_step = episode_step - 1

        # Save rollout tensors periodically
        if args.save_model and current_episode % args.save_model_freq == 0:
            try:
                os.mkdir(f"./saved_params_{run_name}")
            except FileExistsError:
                pass
            try:
                os.mkdir(f"./saved_params_{run_name}/ep{current_episode}")
            except FileExistsError:
                pass
            torch.save(actions,  f"./saved_params_{run_name}/ep{current_episode}/actions_ep{current_episode}.pt")
            torch.save(logprobs, f"./saved_params_{run_name}/ep{current_episode}/logprobs_ep{current_episode}.pt")
            torch.save(rewards,  f"./saved_params_{run_name}/ep{current_episode}/rewards_ep{current_episode}.pt")
            torch.save(dones,    f"./saved_params_{run_name}/ep{current_episode}/dones_ep{current_episode}.pt")
            torch.save(values,   f"./saved_params_{run_name}/ep{current_episode}/values_ep{current_episode}.pt")

        # Bootstrap value for all envs combined
        with torch.no_grad():
            next_t0_team_all = torch.cat([
                torch.cat([next_obs_all[e][0], next_obs_all[e][1]]).unsqueeze(0)
                for e in range(num_envs)
            ], dim=0)  # (num_envs, obs_dim*2)
            next_value = team0_agent.get_value(next_t0_team_all).reshape(1, -1)  # (1, num_envs)

            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.sampling_horizon)):
                if t == args.sampling_horizon - 1:
                    nextnonterminal = 1.0 - next_done_all   # (num_agents,)
                    nextvalues = next_value                  # (1, num_agents)
                else:
                    nextnonterminal = 1.0 - dones[t + 1]    # (num_agents,)
                    nextvalues = values[t + 1]               # (num_agents,)
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values

        # Flatten: (sampling_horizon, num_envs, ...) -> (sampling_horizon * num_envs, ...)
        b_team_obs   = team_obs.reshape(-1, obs_dim * 2)
        b_logprobs   = logprobs.reshape(-1)
        b_actions    = actions.reshape(-1, num_branches * 2)
        b_advantages = advantages.reshape(-1)
        b_returns    = returns.reshape(-1)
        b_values     = values.reshape(-1)

        # Optimizing the policy and value network
        optimize_wall_start = time.perf_counter()
        b_inds = np.arange(args.sampling_horizon * num_envs)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.sampling_horizon * num_envs, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = team0_agent.get_action_and_value(
                    b_team_obs[mb_inds], b_actions.long()[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl    = ((ratio - 1) - logratio).mean()
                    clipfracs   += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss  = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(team0_agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None:
                if approx_kl > args.target_kl:
                    break
        optimize_wall_time = time.perf_counter() - optimize_wall_start

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        update_wall_time = time.perf_counter() - update_wall_start
        env_steps_this_update = args.sampling_horizon * num_envs
        env_steps_per_sec = env_steps_this_update / update_wall_time if update_wall_time > 0 else float("nan")

        # Self-play: sync team1 weights with latest team0 policy
        if update % args.selfplay_update_interval == 0:
            team1_agent.load_state_dict(copy.deepcopy(team0_agent.state_dict()))
            print(f"[self-play] synced team1 weights at update {update}")

        num_updates_for_this_ep += 1
        print(
            f"Completed policy update {num_updates_for_this_ep} for episode {current_episode} "
            f"- used steps {start_step} through {end_step}"
        )
        print(
            f"[timing] update={update} rollout={rollout_wall_time:.2f}s "
            f"optimize={optimize_wall_time:.2f}s total={update_wall_time:.2f}s "
            f"env_steps_per_sec={env_steps_per_sec:.1f}"
        )

        if num_updates_for_this_ep == num_policy_updates_per_ep:
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], current_episode)
            writer.add_scalar("losses/value_loss",         v_loss.item(),          current_episode)
            writer.add_scalar("losses/policy_loss",        pg_loss.item(),         current_episode)
            writer.add_scalar("losses/entropy",            entropy_loss.item(),    current_episode)
            writer.add_scalar("losses/old_approx_kl",      old_approx_kl.item(),   current_episode)
            writer.add_scalar("losses/approx_kl",          approx_kl.item(),       current_episode)
            writer.add_scalar("losses/clipfrac",           np.mean(clipfracs),     current_episode)
            writer.add_scalar("losses/explained_variance", explained_var,          current_episode)
            writer.add_scalar("timing/rollout_seconds",    rollout_wall_time,      current_episode)
            writer.add_scalar("timing/optimize_seconds",   optimize_wall_time,     current_episode)
            writer.add_scalar("timing/update_seconds",     update_wall_time,       current_episode)
            writer.add_scalar("timing/env_steps_per_sec",  env_steps_per_sec,      current_episode)
            writer.add_scalar("charts/episode", current_episode, current_episode)

            print(f"Finished episode {current_episode}, with {num_policy_updates_per_ep} policy updates")
            print("*******************************")

            if args.save_model and current_episode % args.save_model_freq == 0:
                try:
                    os.mkdir(f"./models_{run_name}")
                except FileExistsError:
                    pass
                torch.save(
                    team0_agent.state_dict(),
                    f"./models_{run_name}/agent_{current_episode}.pth",
                )
                print("model saved")

            current_episode += 1
            num_updates_for_this_ep = 0

    executor.shutdown()
    for env in envs:
        env.close()
    writer.close()


if __name__ == "__main__":
    args = Config()
    main(args)
