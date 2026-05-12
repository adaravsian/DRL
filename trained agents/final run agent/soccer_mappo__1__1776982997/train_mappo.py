import copy
import os
import random
import shutil
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

import soccer_twos

from networks import Agent
from eval_vs_ceia import CeiaTeamAgent, run_eval
import ipdb

TEAM0 = [0, 1]   # learner team (gradients computed here)
TEAM1 = [2, 3]   # opponent team (frozen self-play copy)
TEAM_SIZE = 2

GOAL = np.array([15.0, 0.0], dtype=np.float32)   # TEAM0 attacks right goal
SHAPING_ALPHA = 0.1
BALL_APPROACH_ALPHA = 0.03
BALL_ADVANCE_ALPHA = 0.02

REWARD_SCALE = 0.1 # in case rewards are too large and cause gradient issues


@dataclass
class Config:
    exp_name: str = "soccer_mappo"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    render: bool = False
    
    _base_worker_id = random.randint(2, 49)  # chosen fresh each process launch
    worker_id = _base_worker_id

    # Architecture
    shared: bool = False                # True: shared encoder+LSTM; False: separate actor/critic
    hidden_size: int = 1024            # encoder output dim and LSTM hidden dim

    # Logging / saving
    track: bool = False                # set True to enable wandb
    wandb_project_name: str = "soccer-twos-mappo"
    wandb_entity: str = None
    save_model: bool = True
    save_model_freq: int = 50         # save every N episodes

    # Training schedule
    learning_rate: float = 1e-4
    adam_eps: float = 1e-5
    num_episodes: int = 10000
    episode_length: int = 1000         # max steps per episode
    sampling_horizon: int = 4096       # steps collected between policy updates
    anneal_lr: bool = False
    use_scheduler: bool = True           # use CosineAnnealingWarmRestarts; ignored when anneal_lr=True

    # LR scheduler — CosineAnnealingWarmRestarts
    # T_0: policy updates in first cycle; doubles each restart (T_mult=2)
    lr_t0: int = 2000                   # first restart after 200 policy updates
    lr_t_mult: int = 2                 # cycle length multiplier after each restart
    lr_eta_min: float = 5e-7           # minimum learning rate

    # PPO hyperparameters
    gamma: float = 0.99
    gae_lambda: float = 0.95
    seq_len: int = 128                  # BPTT sequence length
    num_minibatches: int = 4           # Number of mini-batches to divide sequences into
    update_epochs: int = 4
    norm_adv: bool = True
    normalize_rewards: bool = False
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.02

    # Self-play: sync opponent weights every N policy updates
    self_play_update_interval: int = 100

    # Evaluation vs CEIA baseline
    # 100 games per update is too slow (~10-30 s/game with Unity + Ray overhead).
    # Use eval_freq to run eval only every N policy updates. Each game runs until a goal
    # or sampling_horizon steps (draw). wins + losses + draws == num_eval_games always.
    eval_freq: int = 20           # run eval every N policy updates
    num_eval_games: int = 20     # games per eval; each ends on a goal or after sampling_horizon steps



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

    _run_dir = f"runs/{run_name}"
    os.makedirs(_run_dir, exist_ok=True)
    _here = os.path.dirname(os.path.abspath(__file__))
    for _src in ("networks.py", "train_mappo.py"):
        shutil.copy(os.path.join(_here, _src), os.path.join(_run_dir, _src))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print("device:", device)
    print(f"worker_id={args.worker_id}")

    # -------------------------------------------------------------------------
    # Environment
    # -------------------------------------------------------------------------
    env = soccer_twos.make(render=args.render, worker_id=args.worker_id, time_scale=50)
    obs_dim = env.observation_space.shape[0]                # 336
    action_branches = list(env.action_space.nvec)           # [3, 3, 3]
    print(f"obs_dim={obs_dim}, action_branches={action_branches}")

    # -------------------------------------------------------------------------
    # CEIA baseline agent
    # -------------------------------------------------------------------------
    print("Loading CEIA baseline agent...")
    ceia_agent = CeiaTeamAgent(device=device)
    print("CEIA baseline agent loaded.")

    # -------------------------------------------------------------------------
    # Agents — one shared network per team
    # -------------------------------------------------------------------------
    team0_agent = Agent(obs_dim, action_branches, hidden_size=args.hidden_size, shared=args.shared).to(device)
    team1_agent = Agent(obs_dim, action_branches, hidden_size=args.hidden_size, shared=args.shared).to(device)
    team1_agent.load_state_dict(copy.deepcopy(team0_agent.state_dict()))
    for p in team1_agent.parameters():
        p.requires_grad_(False)

    optimizer = optim.Adam(team0_agent.parameters(), lr=args.learning_rate, eps=args.adam_eps)
    scheduler = None
    if args.use_scheduler and not args.anneal_lr:
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=args.lr_t0,
            T_mult=args.lr_t_mult,
            eta_min=args.lr_eta_min,
        )

    # -------------------------------------------------------------------------
    # Rollout storage 
    # -------------------------------------------------------------------------
    num_branches = len(action_branches)
    team_obs = torch.zeros((args.sampling_horizon, obs_dim * 2)).to(device)
    actions  = torch.zeros((args.sampling_horizon, num_branches * 2), dtype=torch.long).to(device)
    logprobs = torch.zeros(args.sampling_horizon).to(device)
    rewards  = torch.zeros(args.sampling_horizon).to(device)
    dones    = torch.zeros(args.sampling_horizon).to(device)
    values   = torch.zeros(args.sampling_horizon).to(device)

    # LSTM hidden states stored at each step for BPTT during the update phase.
    # Actor and critic states are tracked separately to support shared=False mode.
    hidden_size = team0_agent.hidden_size
    lstm_h_actor_buf  = torch.zeros((args.sampling_horizon, 1, 1, hidden_size)).to(device)
    lstm_c_actor_buf  = torch.zeros((args.sampling_horizon, 1, 1, hidden_size)).to(device)
    lstm_h_critic_buf = torch.zeros((args.sampling_horizon, 1, 1, hidden_size)).to(device)
    lstm_c_critic_buf = torch.zeros((args.sampling_horizon, 1, 1, hidden_size)).to(device)

    # -------------------------------------------------------------------------
    # Initial reset
    # -------------------------------------------------------------------------
    raw_obs = env.reset()
    next_obs = torch.FloatTensor(np.array([raw_obs[i] for i in range(4)])).to(device)
    next_done = torch.zeros(4).to(device)
    prev_ball_to_goal = None
    prev_team0_ball_dist = None
    prev_ball_x = None

    next_lstm_state0 = team0_agent.get_initial_state(batch_size=1, device=device)
    next_lstm_state1 = team1_agent.get_initial_state(batch_size=1, device=device)
    num_policy_updates_per_ep = max(1, args.episode_length // args.sampling_horizon)
    num_policy_updates_total  = args.num_episodes * num_policy_updates_per_ep

    num_updates_for_this_ep = 0
    current_episode = 1
    episode_step = 0
    episode_rewards = torch.zeros(4).to(device)
    episode_team0_shaped_reward = 0.0
    start_time = time.time()

    n_wins_team0 = 0
    n_draws_team0 = 0
    n_losses_team0 = 0
    current_game_rewards = torch.zeros(4).to(device)
    episode_start_time = time.time()

    for update in range(1, num_policy_updates_total + 1):
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_policy_updates_total
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate
        elif scheduler is not None:
            scheduler.step(update - 1)

        start_step = episode_step
        for step in range(0, args.sampling_horizon):
            team0_obs_step = torch.cat([next_obs[0], next_obs[1]]).unsqueeze(0)
            team1_obs_step = torch.cat([next_obs[2], next_obs[3]]).unsqueeze(0)

            team_obs[step] = team0_obs_step[0]
            dones[step]    = next_done[0]
            
            actor_state, critic_state = next_lstm_state0
            lstm_h_actor_buf[step]  = actor_state[0]
            lstm_c_actor_buf[step]  = actor_state[1]
            lstm_h_critic_buf[step] = critic_state[0]
            lstm_c_critic_buf[step] = critic_state[1]

            with torch.no_grad():
                action, logprob, _, value, next_lstm_state0 = team0_agent.get_action_and_value(
                    team0_obs_step, next_lstm_state0, next_done[0:1]
                )
                values[step]   = value.item()
            actions[step]  = action[0]
            logprobs[step] = logprob[0]

            with torch.no_grad():
                action1, _, _, _, next_lstm_state1 = team1_agent.get_action_and_value(
                    team1_obs_step, next_lstm_state1, next_done[0:1]
                )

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
            rewards[step] = shaped_reward * REWARD_SCALE
            episode_team0_shaped_reward += shaped_reward

            next_obs  = torch.FloatTensor(np.array([raw_obs[i] for i in range(4)])).to(device)
            next_done = torch.full((4,), float(raw_done["__all__"])).to(device)
            episode_rewards += torch.FloatTensor([raw_reward[i] for i in range(4)]).to(device)
            current_game_rewards += torch.FloatTensor([raw_reward[i] for i in range(4)]).to(device)

            episode_step += 1

            if any(raw_done.values()):
                team0_game_reward = current_game_rewards[TEAM0].sum().item()
                team1_game_reward = current_game_rewards[TEAM1].sum().item()
                
                # --- NEW: LOG THE MATCH RETURN TO TENSORBOARD IMMEDIATELY ---
                writer.add_scalar("match/team0_return", team0_game_reward, current_episode * args.sampling_horizon + step)
                writer.add_scalar("match/team1_return", team1_game_reward, current_episode * args.sampling_horizon + step)
                
                if team0_game_reward > 0:
                    n_wins_team0 += 1
                elif team0_game_reward < 0:
                    n_losses_team0 += 1
                else:
                    n_draws_team0 += 1
                current_game_rewards = torch.zeros(4).to(device)

                raw_obs = env.reset()
                next_obs  = torch.FloatTensor(np.array([raw_obs[i] for i in range(4)])).to(device)
                # Do NOT reset next_done to zeros here. Keep it as 1.0 so that the
                # next iteration stores the episode boundary correctly in dones[step].
                # It will become 0 again naturally on the next env.step() call (line 208).
                next_lstm_state0 = team0_agent.get_initial_state(batch_size=1, device=device)
                next_lstm_state1 = team1_agent.get_initial_state(batch_size=1, device=device)

                prev_ball_to_goal = None
                prev_team0_ball_dist = None
                prev_ball_x = None

        episode_rewards_accum = episode_rewards.clone()
        end_step = episode_step - 1

        if args.save_model and current_episode % args.save_model_freq == 0:
            os.makedirs(f"./saved_params_{run_name}/ep{current_episode}", exist_ok=True)
            torch.save(actions,  f"./saved_params_{run_name}/ep{current_episode}/actions_ep{current_episode}.pt")
            torch.save(logprobs, f"./saved_params_{run_name}/ep{current_episode}/logprobs_ep{current_episode}.pt")
            torch.save(rewards,  f"./saved_params_{run_name}/ep{current_episode}/rewards_ep{current_episode}.pt")
            torch.save(dones,    f"./saved_params_{run_name}/ep{current_episode}/dones_ep{current_episode}.pt")
            torch.save(values,   f"./saved_params_{run_name}/ep{current_episode}/values_ep{current_episode}.pt")

        if args.normalize_rewards:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        with torch.no_grad():
            next_team0_obs = torch.cat([next_obs[0], next_obs[1]]).unsqueeze(0)
            next_value, _ = team0_agent.get_value(next_team0_obs, next_lstm_state0, next_done[0:1])
            next_value = next_value.item()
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

        # -------------------------------------------------------------------------
        # PPO UPDATE (Fixed for BPTT sequences)
        # -------------------------------------------------------------------------
        assert args.sampling_horizon % args.seq_len == 0, "sampling_horizon must be divisible by seq_len"
        num_sequences = args.sampling_horizon // args.seq_len
        seq_minibatch_size = num_sequences // args.num_minibatches
        
        b_seq_inds = np.arange(num_sequences)
        clipfracs = []
        
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_seq_inds)
            
            for start_seq in range(0, num_sequences, seq_minibatch_size):
                end_seq = start_seq + seq_minibatch_size
                mb_seq_inds = b_seq_inds[start_seq:end_seq]
                
                mb_inds = np.zeros((seq_minibatch_size, args.seq_len), dtype=np.int64)
                for i, seq_idx in enumerate(mb_seq_inds):
                    mb_inds[i] = np.arange(seq_idx * args.seq_len, (seq_idx + 1) * args.seq_len)
                
                flat_mb_inds = mb_inds.flatten()
                
                # Fetch starting hidden states for these sequences
                start_steps = mb_seq_inds * args.seq_len
                mb_actor_h  = lstm_h_actor_buf[start_steps].squeeze(2).permute(1, 0, 2)
                mb_actor_c  = lstm_c_actor_buf[start_steps].squeeze(2).permute(1, 0, 2)
                mb_critic_h = lstm_h_critic_buf[start_steps].squeeze(2).permute(1, 0, 2)
                mb_critic_c = lstm_c_critic_buf[start_steps].squeeze(2).permute(1, 0, 2)
                mb_lstm_state = ((mb_actor_h, mb_actor_c), (mb_critic_h, mb_critic_c))

                # Reshape rollout data into (batch_size, seq_len, ...)
                mb_obs     = b_team_obs[flat_mb_inds].view(seq_minibatch_size, args.seq_len, -1)
                mb_actions = b_actions.long()[flat_mb_inds].view(seq_minibatch_size, args.seq_len, -1)
                mb_dones   = dones[flat_mb_inds].view(seq_minibatch_size, args.seq_len)

                _, newlogprob, entropy, newvalue, _ = team0_agent.get_action_and_value(
                    mb_obs, mb_lstm_state, mb_dones, mb_actions
                )
                
                # Flatten outputs to compute standard PPO loss over flat indices
                newlogprob = newlogprob.view(-1)
                newvalue   = newvalue.view(-1)
                entropy    = entropy.view(-1)
                
                logratio = newlogprob - b_logprobs[flat_mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl     = ((ratio - 1) - logratio).mean()
                    clipfracs    += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[flat_mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                        mb_advantages.std() + 1e-8
                    )

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss  = torch.max(pg_loss1, pg_loss2).mean()

                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[flat_mb_inds]) ** 2
                    v_clipped = b_values[flat_mb_inds] + torch.clamp(
                        newvalue - b_values[flat_mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[flat_mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[flat_mb_inds]) ** 2).mean()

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

        if update % args.self_play_update_interval == 0:
            team1_agent.load_state_dict(copy.deepcopy(team0_agent.state_dict()))
            print(f"[self-play] synced team1 weights at update {update}")

        if update % args.eval_freq == 0:
            print(f"[eval] running {args.num_eval_games} games vs CEIA baseline...")
            eval_start = time.time()
            eval_wins, eval_draws, eval_losses = run_eval(
                team0_agent, ceia_agent, env,
                args.num_eval_games, args.sampling_horizon, device, len(action_branches),
            )
            eval_duration = time.time() - eval_start
            eval_win_rate = eval_wins / args.num_eval_games
            writer.add_scalar("eval/wins_vs_ceia",    eval_wins,    update)
            writer.add_scalar("eval/draws_vs_ceia",   eval_draws,   update)
            writer.add_scalar("eval/losses_vs_ceia",  eval_losses,  update)
            writer.add_scalar("eval/win_rate_vs_ceia", eval_win_rate, update)
            writer.add_scalar("eval/duration_s",      eval_duration, update)
            print(
                f"[eval] update {update} | "
                f"W={eval_wins} D={eval_draws} L={eval_losses} "
                f"win_rate={eval_win_rate:.2f} ({eval_duration:.1f}s)"
            )
            # Eval used the training env — reset it and the LSTM states before resuming
            raw_obs = env.reset()
            next_obs = torch.FloatTensor(np.array([raw_obs[i] for i in range(4)])).to(device)
            next_done = torch.zeros(4).to(device)
            next_lstm_state0 = team0_agent.get_initial_state(batch_size=1, device=device)
            next_lstm_state1 = team1_agent.get_initial_state(batch_size=1, device=device)
            prev_ball_to_goal = None
            prev_team0_ball_dist = None
            prev_ball_x = None

        num_updates_for_this_ep += 1
        print(
            f"Completed policy update {num_updates_for_this_ep} for episode {current_episode} "
            f"- used steps {start_step} through {end_step}"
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

            duration = time.time() - episode_start_time
            writer.add_scalar("charts/duration",       duration,       current_episode)
            writer.add_scalar("charts/n_wins_team0",   n_wins_team0,   current_episode)
            writer.add_scalar("charts/n_draws_team0",  n_draws_team0,  current_episode)
            writer.add_scalar("charts/n_losses_team0", n_losses_team0, current_episode)

            print(f"Finished episode {current_episode}, with {num_policy_updates_per_ep} policy updates")
            print(f"Mean episodic return: {episode_rewards.mean().item():.4f}")
            print(f"Team 0 return: {episode_rewards_accum[TEAM0].sum().item():.4f} | Team 1 return: {episode_rewards_accum[TEAM1].sum().item():.4f}")
            print(f"Team 0 shaped return: {episode_team0_shaped_reward:.4f} | Team 1 shaped return: {episode_team0_shaped_reward:.4f}")
            
            print("*******************************")

            if args.save_model and current_episode % args.save_model_freq == 0:
                os.makedirs(f"./models_{run_name}", exist_ok=True)
                torch.save(
                    team0_agent.state_dict(),
                    f"./models_{run_name}/agent_{current_episode}.pth",
                )
                print("model saved")

            episode_rewards = torch.zeros(4).to(device)
            n_wins_team0 = 0
            n_draws_team0 = 0
            n_losses_team0 = 0
            episode_start_time = time.time()
            episode_team0_shaped_reward = 0.0

            current_episode += 1
            num_updates_for_this_ep = 0

    env.close()
    writer.close()


if __name__ == "__main__":
    args = Config()
    main(args)