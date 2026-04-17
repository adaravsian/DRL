import copy
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

import soccer_twos

from agent_architectures import Agent
# import ipdb

TEAM0 = [0, 1]   # learner team (gradients computed here)
TEAM1 = [2, 3]   # opponent team (frozen self-play copy)
TEAM_SIZE = 2
GOAL = np.array([15.0, 0.0], dtype=np.float32)   # TEAM0 attacks right goal
SHAPING_ALPHA = 0.1
BALL_APPROACH_ALPHA = 0.03
BALL_ADVANCE_ALPHA = 0.02


@dataclass
class Config:
    exp_name: str = "soccer_mappo"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    render: bool = False

    # Logging / saving
    track: bool = False                # set True to enable wandb
    wandb_project_name: str = "soccer-twos-mappo"
    wandb_entity: str = None
    save_model: bool = True
    save_model_freq: int = 100         # save every N episodes

    # Training schedule (same structure as original)
    learning_rate: float = 2.5e-4
    adam_eps: float = 1e-5
    num_episodes: int = 10000
    episode_length: int = 1000         # max steps per episode
    sampling_horizon: int = 1024       # steps collected between policy updates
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
    self_play_update_interval: int = 100


def main(args: Config):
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
    # Environment
    # -------------------------------------------------------------------------
    env = soccer_twos.make(render=args.render)
    obs_dim = env.observation_space.shape[0]                # 336
    action_branches = list(env.action_space.nvec)           # [3, 3, 3]
    print(f"obs_dim={obs_dim}, action_branches={action_branches}")

    # -------------------------------------------------------------------------
    # Agents — one shared network per team
    # team0_agent is the learner; team1_agent is a frozen self-play copy
    # -------------------------------------------------------------------------
    team0_agent = Agent(obs_dim, action_branches).to(device)
    team1_agent = Agent(obs_dim, action_branches).to(device)
    team1_agent.load_state_dict(copy.deepcopy(team0_agent.state_dict()))
    for p in team1_agent.parameters():
        p.requires_grad_(False)

    optimizer = optim.Adam(team0_agent.parameters(), lr=args.learning_rate, eps=args.adam_eps)

    # -------------------------------------------------------------------------
    # Rollout storage — one entry per step (network runs once per team per step)
    # actions are joint: (sampling_horizon, num_branches * 2)
    # -------------------------------------------------------------------------
    num_branches = len(action_branches)
    team_obs = torch.zeros((args.sampling_horizon, obs_dim * 2)).to(device)
    actions  = torch.zeros((args.sampling_horizon, num_branches * 2), dtype=torch.long).to(device)
    logprobs = torch.zeros(args.sampling_horizon).to(device)
    rewards  = torch.zeros(args.sampling_horizon).to(device)
    dones    = torch.zeros(args.sampling_horizon).to(device)
    values   = torch.zeros(args.sampling_horizon).to(device)

    # -------------------------------------------------------------------------
    # Initial reset
    # -------------------------------------------------------------------------
    raw_obs = env.reset()
    # next_obs: (4, obs_dim) — all agents; index with TEAM0/TEAM1 to split teams
    next_obs = torch.FloatTensor(np.array([raw_obs[i] for i in range(4)])).to(device)
    next_done = torch.zeros(4).to(device)
    prev_ball_to_goal = None
    prev_team0_ball_dist = None
    prev_ball_x = None

    num_policy_updates_per_ep = max(1, args.episode_length // args.sampling_horizon)
    num_policy_updates_total  = args.num_episodes * num_policy_updates_per_ep

    num_updates_for_this_ep = 0
    current_episode = 1
    episode_step = 0
    episode_rewards = torch.zeros(4).to(device)
    episode_team0_shaped_reward = 0.0
    start_time = time.time()

    """
    load a pre-trained agent if needed:
    """
    # team0_agent.load_state_dict(torch.load("./models_.../agent_X.pth"))

    for update in range(1, num_policy_updates_total + 1):
        # annealing the learning rate if instructed to do so
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_policy_updates_total
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        # collect data for policy update
        start_step = episode_step
        for step in range(0, args.sampling_horizon):
            # Build team observations (concat both teammates' obs) — shape (1, obs_dim*2)
            team0_obs_step = torch.cat([next_obs[0], next_obs[1]]).unsqueeze(0)
            team1_obs_step = torch.cat([next_obs[2], next_obs[3]]).unsqueeze(0)

            team_obs[step] = team0_obs_step[0]
            dones[step]    = next_done[0]

            with torch.no_grad():
                action, logprob, _, value = team0_agent.get_action_and_value(team0_obs_step)
                values[step]   = value.item()
            actions[step]  = action[0]
            logprobs[step] = logprob[0]

            with torch.no_grad():
                action1, _, _, _ = team1_agent.get_action_and_value(team1_obs_step)

            # Split joint actions: first num_branches = agent 0, next = agent 1
            env_action = {
                0: action[0, :num_branches].cpu().numpy(),
                1: action[0, num_branches:].cpu().numpy(),
                2: action1[0, :num_branches].cpu().numpy(),
                3: action1[0, num_branches:].cpu().numpy(),
            }
            raw_obs, raw_reward, raw_done, info = env.step(env_action)
            # ipdb.set_trace()

            team0_positions = [info[i]["player_info"]["position"] for i in TEAM0]
            ball_pos = info[0]["ball_info"]["position"]
            ball_to_goal = np.linalg.norm(ball_pos - GOAL)
            team0_ball_dist = float(
                np.mean([np.linalg.norm(player_pos - ball_pos) for player_pos in team0_positions])
            )
            ball_x = float(ball_pos[0])

            if prev_ball_to_goal is None:
                progress_reward = 0.0
            else:
                progress_reward = SHAPING_ALPHA * (prev_ball_to_goal - ball_to_goal)
                progress_reward = float(np.clip(progress_reward, -0.05, 0.05))

            if prev_team0_ball_dist is None:
                approach_reward = 0.0
            else:
                approach_reward = BALL_APPROACH_ALPHA * (prev_team0_ball_dist - team0_ball_dist)
                approach_reward = float(np.clip(approach_reward, -0.02, 0.02))

            if prev_ball_x is None:
                advance_reward = 0.0
            else:
                advance_reward = BALL_ADVANCE_ALPHA * (ball_x - prev_ball_x)
                advance_reward = float(np.clip(advance_reward, -0.02, 0.02))

            prev_ball_to_goal = ball_to_goal
            prev_team0_ball_dist = team0_ball_dist
            prev_ball_x = ball_x

            team_env_reward = float(sum(raw_reward[i] for i in TEAM0))
            shaped_reward = team_env_reward + progress_reward + approach_reward + advance_reward
            rewards[step] = shaped_reward
            episode_team0_shaped_reward += shaped_reward

            next_obs  = torch.FloatTensor(np.array([raw_obs[i] for i in range(4)])).to(device)
            next_done = torch.full((4,), float(raw_done["__all__"])).to(device)
            episode_rewards += torch.FloatTensor([raw_reward[i] for i in range(4)]).to(device)

            episode_step += 1

            # reset on episode boundary
            if any(raw_done.values()):
                raw_obs = env.reset()
                next_obs  = torch.FloatTensor(np.array([raw_obs[i] for i in range(4)])).to(device)
                next_done = torch.zeros(4).to(device)

                prev_ball_to_goal = None
                prev_team0_ball_dist = None
                prev_ball_x = None

        episode_rewards_accum = episode_rewards.clone()
        end_step = episode_step - 1

        # save rollout tensors periodically (mirrors original save logic)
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

        # bootstrap value if not done
        with torch.no_grad():
            next_team0_obs = torch.cat([next_obs[0], next_obs[1]]).unsqueeze(0)
            next_value = team0_agent.get_value(next_team0_obs).item()
            advantages = torch.zeros(args.sampling_horizon).to(device)
            lastgaelam = 0
            for t in reversed(range(args.sampling_horizon)):
                if t == args.sampling_horizon - 1:
                    nextnonterminal = 1.0 - next_done[0].item()
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1].item()
                    nextvalues = values[t + 1].item()
                delta = rewards[t].item() + args.gamma * nextvalues * nextnonterminal - values[t].item()
                advantages[t] = lastgaelam = (
                    delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values

        b_team_obs   = team_obs
        b_logprobs   = logprobs
        b_actions    = actions
        b_advantages = advantages
        b_returns    = returns
        b_values     = values

        # Optimizing the policy and value network
        b_inds = np.arange(args.sampling_horizon)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.sampling_horizon, args.minibatch_size):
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

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss  = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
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

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # self-play: sync team 1 weights with latest team 0 policy
        if update % args.self_play_update_interval == 0:
            team1_agent.load_state_dict(copy.deepcopy(team0_agent.state_dict()))
            print(f"[self-play] synced team1 weights at update {update}")

        num_updates_for_this_ep += 1
        print(
            f"Completed policy update {num_updates_for_this_ep} for episode {current_episode} "
            f"- used steps {start_step} through {end_step}"
        )

        if num_updates_for_this_ep == num_policy_updates_per_ep:
            # episode finished — log and reset
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], current_episode)
            writer.add_scalar("losses/value_loss",         v_loss.item(),          current_episode)
            writer.add_scalar("losses/policy_loss",        pg_loss.item(),         current_episode)
            writer.add_scalar("losses/entropy",            entropy_loss.item(),    current_episode)
            writer.add_scalar("losses/old_approx_kl",      old_approx_kl.item(),   current_episode)
            writer.add_scalar("losses/approx_kl",          approx_kl.item(),       current_episode)
            writer.add_scalar("losses/clipfrac",           np.mean(clipfracs),     current_episode)
            writer.add_scalar("losses/explained_variance", explained_var,          current_episode)
            writer.add_scalar("charts/mean_episodic_return", episode_rewards.mean().item(), current_episode)
            writer.add_scalar("charts/team0_shaped_return", episode_team0_shaped_reward, current_episode)

            for agent_idx in range(4):
                writer.add_scalar(
                    f"charts/episodic_return-agent{agent_idx}",
                    episode_rewards_accum[agent_idx].item(),
                    current_episode,
                )

            writer.add_scalar("charts/team0_return", episode_rewards_accum[TEAM0].sum().item(), current_episode)
            writer.add_scalar("charts/team1_return", episode_rewards_accum[TEAM1].sum().item(), current_episode)
            writer.add_scalar("charts/episode", current_episode, current_episode)

            print(f"Finished episode {current_episode}, with {num_policy_updates_per_ep} policy updates")
            print(f"Mean episodic return: {episode_rewards.mean().item():.4f}")
            print(f"Team 0 return: {episode_rewards_accum[TEAM0].sum().item():.4f} | Team 1 return: {episode_rewards_accum[TEAM1].sum().item():.4f}")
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

            # start a new episode
            raw_obs = env.reset()
            next_obs  = torch.FloatTensor(np.array([raw_obs[i] for i in range(4)])).to(device)
            next_done = torch.zeros(4).to(device)
            episode_rewards = torch.zeros(4).to(device)
            episode_team0_shaped_reward = 0.0

            current_episode += 1
            num_updates_for_this_ep = 0

    env.close()
    writer.close()


if __name__ == "__main__":
    args = Config()
    main(args)
