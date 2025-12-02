import os
import time
from typing import Any, Optional
from collections import deque

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal

from gymnasium.vector import VectorEnv

from tqdm import tqdm

from .network import ActorCritic, ResActorCritic, NoiseActor, NoiseCritic, Critic
from .diffusion_policy import DiffusionPolicy
from .replay_buffer import ReplayBuffer, ReplayBufferSample


"""
TODO: This skeleton code serves as a guideline;
feel free to modify or replace any part of it.
"""


class PPO:
    def __init__(
        self,
        vec_env: VectorEnv,
        ent_coef: float,
        learning_rate: float,
        device: Optional[str] = None,
        seed: Optional[int] = None,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        checkpoint_freq: int = int(2e5),
        checkpoint_prefix: Optional[str] = None,
        writer=None,
        use_wandb=False,
        # TODO: Freely change parameters
        obs_dim: int = 720,
        act_dim: int = 2,
        action_high: float = None,
        action_low: float = None,
    ):
        self.env = vec_env
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ent_coef = ent_coef
        self.lr = learning_rate
        self.seed = seed
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.epochs = n_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.checkpoint_freq = checkpoint_freq
        self.checkpoint_prefix = checkpoint_prefix
        self.writer = writer
        self.use_wandb = use_wandb

        """
        TODO: Freely define attributes, methods, etc.
        """

        if self.use_wandb:
            import wandb

            self.wandb = wandb

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_envs = 1 if self.env is None else self.env.num_envs

        self.policy = ActorCritic(self.obs_dim, self.act_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)

        self.total_steps = 0

        self.kwargs = {
            "ent_coef": ent_coef,
            "learning_rate": learning_rate,
            "seed": seed,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "n_epochs": n_epochs,
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "clip_range": clip_range,
            "vf_coef": vf_coef,
            "max_grad_norm": max_grad_norm,
            "checkpoint_freq": checkpoint_freq,
            "checkpoint_prefix": checkpoint_prefix,
            # "writer": writer,
            # "use_wandb": use_wandb,
            # TODO: Freely change parameters
            "action_high": action_high,
            "action_low": action_low,
        }

    def _select_action(self, obs_tensor: torch.Tensor):
        # You may use this method, but it's not necessary.
        with torch.no_grad():
            mu, value, logstd = self.policy(obs_tensor)

            std = logstd.exp()
            dist = Normal(mu, std)

            action = dist.sample()
            logprob = dist.log_prob(action)
            logprob = logprob.sum(-1)

        return action, logprob, value

    def _evaluate_actions(self, obs_tensor: torch.Tensor, actions: torch.Tensor):
        # You may use this method, but it's not necessary.
        mu, value, logstd = self.policy(obs_tensor)

        std = logstd.exp()
        dist = Normal(mu, std)
        logprob = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)

        return logprob, entropy, value

    def learn(self, total_timesteps: int):
        obs, _ = self.env.reset()
        obs = np.array(obs)
        if obs.ndim == 1:
            obs = np.expand_dims(obs, 0)

        """
        TODO: train the agent using PPO algorithm
        (e.g.: collect rollouts into a buffer, compute GAE and losses, 
        perform minibatch updates, optimize the networks... etc.)
        """

        start_time = time.time()
        with tqdm(total=total_timesteps, ncols=100) as pbar:
            while self.total_steps < total_timesteps:
                old_total_steps = self.total_steps

                num_steps = self.n_steps
                # TODO: init rollout
                
                # 1. Rollout buffer initialization
                b_obs = []
                b_logprobs = []
                b_actions = []
                b_rewards = []
                b_dones = []
                b_values = []

                # for logging
                ep_ret_list, ep_len_list = [], []

                # 2. Rollout Phase
                for step in range(num_steps):
                    # TODO: do rollout

                    # for logging
                    # if "episode" in infos:
                    #     env_dones = infos.get("_episode", [])
                    #     for i, done in enumerate(env_dones):
                    #         if done:
                    #             ep_ret_list.append(infos["episode"]["r"][i])
                    #             ep_len_list.append(infos["episode"]["l"][i])

                    # obs = np.array(next_obs)
                    # self.total_steps += self.num_envs
                    # if self.total_steps >= total_timesteps:
                    #     break

                    self.total_steps += self.num_envs

                    # Get action
                    obs_tensor = self._process_obs(obs)
                    action, logprob, value = self._select_action(obs_tensor)

                    # Step env
                    next_obs, rewards, terminates, truncates, infos = self.env.step(action.cpu().numpy())

                    dones = np.logical_or(terminates, truncates)

                    # Store data
                    b_obs.append(obs)
                    b_actions.append(action.cpu().numpy())
                    b_logprobs.append(logprob.cpu().numpy())
                    b_rewards.append(rewards)
                    b_dones.append(dones)
                    b_values.append(value.flatten().cpu().numpy())

                    obs = next_obs

                #  for logging
                if "final_info" in infos:
                    for info in info["final_info"]:
                        if info and "episode" in info:
                            ep_ret_list.append(infos["episode"]["r"])
                            ep_len_list.append(infos["episode"]["l"])

                # 3. GAE (Advantage) Calculation
                with torch.no_grad():
                    next_obs_tensor = self._process_obs(next_obs)
                    _, next_value, _ = self.policy(next_obs_tensor)
                    next_value = next_value.flatten().cpu().numpy()

                b_obs =  np.array(b_obs)
                b_actions = np.array(b_actions)
                b_logprobs = np.array(b_logprobs)
                b_rewards = np.array(b_rewards)
                b_dones = np.array(b_dones)
                b_values = np.array(b_values)

                advantages = np.zeros_like(b_rewards)
                lastgaelam = 0
                for t in reversed(range(num_steps)):
                    if t == num_steps - 1:
                        nextnonterminal = 1.0 - dones
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - b_dones[t+1]
                        nextvalues = b_values[t+1]
                    delta = b_rewards[t] + self.gamma * nextvalues * nextnonterminal - b_values[t]
                    advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * nextnonterminal * lastgaelam

                returns = advantages + b_values

                # 4. Optimization Phase
                b_obs = b_obs.reshape((-1, self.obs_dim))
                b_logprobs = b_logprobs.reshape(-1)
                b_actions = b_actions.reshape((-1, self.act_dim))
                b_advantages = advantages.reshape(-1)
                b_returns = returns.reshape(-1)
                b_values = b_values.reshape(-1)

                b_obs_tensor = self._process_obs(b_obs)
                b_logprobs_tensor = torch.tensor(b_logprobs, dtype=torch.float32, device=self.device)
                b_actions_tensor = torch.tensor(b_actions, dtype=torch.float32, device=self.device)
                b_advantages_tensor = torch.tensor(b_advantages, dtype=torch.float32, device=self.device)
                b_returns_tensor = torch.tensor(b_returns, dtype=torch.float32, device=self.device)
                b_values_tensor = torch.tensor(b_values, dtype=torch.float32, device=self.device)

                # for logging
                # self._log("charts/ep_ret_mean", np.mean(ep_ret_list), self.total_steps)
                # self._log("charts/ep_len_mean", np.mean(ep_len_list), self.total_steps)

                # TODO: calculate the advatages and returns 

                b_v_loss, b_p_loss, b_entropy = [], [], []  # for logging

                dataset_size = self.n_steps * self.num_envs
                b_inds = np.arange(dataset_size)
                minibatch_size = self.batch_size

                for epoch in range(self.epochs):
                    np.random.shuffle(b_inds)
                    for start in range(0, dataset_size, minibatch_size):
                        end = start + minibatch_size
                        mb_inds = b_inds[start:end]

                        newlogprob, entropy, newvalue = self._evaluate_actions(
                            b_obs_tensor[mb_inds], b_actions_tensor[mb_inds]
                        )

                        logratio = newlogprob - b_logprobs_tensor[mb_inds]
                        ratio = logratio.exp()

                        mb_advantages = b_advantages_tensor[mb_inds]
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                        # Policy Loss
                        pg_loss1 = -mb_advantages * ratio
                        pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        # Value Loss
                        newvalue = newvalue.view(-1)
                        v_loss = 0.5 * ((newvalue - b_returns_tensor[mb_inds]) ** 2).mean()

                        # Entropy Loss
                        entropy_loss = entropy.mean()

                        loss = pg_loss - self.ent_coef * entropy_loss + self.vf_coef * v_loss

                        self.optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                        self.optimizer.step()

                        # Append losses for logging
                        b_v_loss.append(v_loss.item())
                        b_p_loss.append(pg_loss.item())
                        b_entropy.append(entropy_loss.item())

                # TODO: update the model with PPO losses, calculated from the mini-batches

                self._log("losses/value_loss", np.mean(b_v_loss), self.total_steps)
                self._log("losses/policy_loss", np.mean(b_p_loss), self.total_steps)
                self._log("losses/entropy", np.mean(b_entropy), self.total_steps)
                self._log("charts/SPS", int(self.total_steps / (time.time() - start_time)), self.total_steps)

                if (old_total_steps // self.checkpoint_freq) < (self.total_steps // self.checkpoint_freq):
                    save_step = (self.total_steps // self.checkpoint_freq) * self.checkpoint_freq
                    self.save(f"{self.checkpoint_prefix}_{save_step}.pt")

                pbar.update(self.total_steps - old_total_steps)

                # reward & loss
                log_str = {}
                if ep_ret_list:
                    log_str["Reward"] = f"{np.mean(ep_ret_list):.2f}"
                if 'v_loss' in locals():
                    log_str["V_Loss"] = f"{v_loss.item():.4f}"

                pbar.set_postfix(log_str)

                pbar.update(self.total_steps - old_total_steps)

        print("Learning finished")

    def save(self, model_path: str):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "total_steps": self.total_steps,
                "kwargs": self.kwargs,
            },
            model_path,
        )
        print(f"Saved model to {model_path}")

    @classmethod
    def load(cls, model_path: str, vec_env: VectorEnv = None, device: Optional[str] = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        checkpoint = torch.load(model_path, map_location=device)

        kwargs = checkpoint.get("kwargs", {})

        model = cls(vec_env=vec_env, device=device, **kwargs)

        model.policy.load_state_dict(checkpoint["policy_state_dict"])
        model.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        model.total_steps = checkpoint.get("total_steps", 0)

        print(f"Loaded model from {model_path}")
        return model

    def predict(self, raw_obs: Any, deterministic: bool = False) -> np.ndarray:
        obs_arr = np.asarray(raw_obs)
        if obs_arr.ndim == 1:
            obs_arr = np.expand_dims(obs_arr, 0)

        obs_tensor = self._process_obs(obs_arr)
        with torch.no_grad():
            mu, _, logstd = self.policy(obs_tensor)

            std = logstd.exp()
            if deterministic:
                actions = mu
            else:
                dist = Normal(mu, std)
                actions = dist.sample()

            return self._process_act(actions)

    def _process_obs(self, scan_array: np.ndarray) -> torch.Tensor:
        """
        TODO: preprocess observations for model input
        """
        obs_tensor = torch.tensor(scan_array, dtype=torch.float32, device=self.device)
        return obs_tensor

    def _process_act(self, action_tensor: torch.Tensor) -> np.ndarray:
        """
        TODO: postprocess actions for model output
        """
        action_array = action_tensor.detach().cpu().numpy()
        return action_array

    def _log(self, tag: str, value: float, step: int):
        if self.use_wandb:
            self.wandb.log({tag: value, "global_step": step})
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)


class SpeedFixedPPO:
    def __init__(
        self,
        vec_env: VectorEnv,
        ent_coef: float,
        learning_rate: float,
        device: Optional[str] = None,
        seed: Optional[int] = None,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        checkpoint_freq: int = int(2e5),
        checkpoint_prefix: Optional[str] = None,
        writer=None,
        use_wandb=False,
        # TODO: Freely change parameters
        obs_dim: int = 720,
        act_dim: int = 2,
        action_high: float = None,
        action_low: float = None,
    ):
        self.env = vec_env
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ent_coef = ent_coef
        self.lr = learning_rate
        self.seed = seed
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.epochs = n_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.checkpoint_freq = checkpoint_freq
        self.checkpoint_prefix = checkpoint_prefix
        self.writer = writer
        self.use_wandb = use_wandb

        """
        TODO: Freely define attributes, methods, etc.
        """

        if self.use_wandb:
            import wandb

            self.wandb = wandb

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.obs_dim = obs_dim
        self.act_dim = act_dim  # Keep act_dim=2 for environment compatibility
        self.steer_dim = 1  # Policy only predicts steering
        self.num_envs = 1 if self.env is None else self.env.num_envs

        # Policy only learns steering (1D), speed is always fixed to 1.0
        self.policy = ActorCritic(self.obs_dim, self.steer_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.lr)

        self.total_steps = 0

        self.kwargs = {
            "ent_coef": ent_coef,
            "learning_rate": learning_rate,
            "seed": seed,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "n_epochs": n_epochs,
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "clip_range": clip_range,
            "vf_coef": vf_coef,
            "max_grad_norm": max_grad_norm,
            "checkpoint_freq": checkpoint_freq,
            "checkpoint_prefix": checkpoint_prefix,
            # "writer": writer,
            # "use_wandb": use_wandb,
            # TODO: Freely change parameters
            "action_high": action_high,
            "action_low": action_low,
        }

    def _select_action(self, obs_tensor: torch.Tensor):
        """
        Select action with fixed speed (normalized 1.0 = max_speed).
        Policy only predicts steering (1D), speed is always 1.0 (normalized).
        Returns 2D action [steer, speed=1.0] for environment compatibility.
        """
        with torch.no_grad():
            mu, value, logstd = self.policy(obs_tensor)  # mu, logstd are (batch, 1) - only steering

            std = logstd.exp()
            dist = Normal(mu, std)

            steer_action = dist.sample()  # (batch, 1) - only steering
            logprob = dist.log_prob(steer_action).sum(-1)  # Sum over action dim (which is 1)
            
            # Pad with fixed speed=1.0 to create 2D action for environment
            speed_fixed = torch.ones_like(steer_action)  # (batch, 1) - speed = 1.0
            action = torch.cat([steer_action, speed_fixed], dim=-1)  # (batch, 2) - [steer, speed]

        return action, logprob, value

    def _evaluate_actions(self, obs_tensor: torch.Tensor, actions: torch.Tensor):
        """
        Evaluate actions. Policy only predicts steering, so extract steering from 2D actions.
        actions: (batch, 2) - [steer, speed], but we only evaluate steering
        """
        mu, value, logstd = self.policy(obs_tensor)  # mu, logstd are (batch, 1) - only steering

        std = logstd.exp()
        dist = Normal(mu, std)
        
        # Extract steering component (first dimension) from 2D actions
        steer_actions = actions[:, 0:1]  # (batch, 1) - extract steering only
        
        logprob = dist.log_prob(steer_actions).sum(-1)  # Sum over action dim (which is 1)
        entropy = dist.entropy().sum(-1)

        return logprob, entropy, value

    def learn(self, total_timesteps: int):
        obs, _ = self.env.reset()
        obs = np.array(obs)
        if obs.ndim == 1:
            obs = np.expand_dims(obs, 0)

        """
        TODO: train the agent using PPO algorithm
        (e.g.: collect rollouts into a buffer, compute GAE and losses, 
        perform minibatch updates, optimize the networks... etc.)
        """

        start_time = time.time()
        with tqdm(total=total_timesteps, ncols=100) as pbar:
            while self.total_steps < total_timesteps:
                old_total_steps = self.total_steps

                num_steps = self.n_steps
                # TODO: init rollout
                
                # 1. Rollout buffer initialization
                b_obs = []
                b_logprobs = []
                b_actions = []
                b_rewards = []
                b_dones = []
                b_values = []

                # for logging
                ep_ret_list, ep_len_list = [], []

                # 2. Rollout Phase
                for step in range(num_steps):
                    # TODO: do rollout

                    # for logging
                    # if "episode" in infos:
                    #     env_dones = infos.get("_episode", [])
                    #     for i, done in enumerate(env_dones):
                    #         if done:
                    #             ep_ret_list.append(infos["episode"]["r"][i])
                    #             ep_len_list.append(infos["episode"]["l"][i])

                    # obs = np.array(next_obs)
                    # self.total_steps += self.num_envs
                    # if self.total_steps >= total_timesteps:
                    #     break

                    self.total_steps += self.num_envs

                    # Get action (returns 2D [steer, speed=1.0] from _select_action)
                    obs_tensor = self._process_obs(obs)
                    action, logprob, value = self._select_action(obs_tensor)
                    # action is already 2D with speed=1.0

                    # Step env
                    action_np = action.cpu().numpy()  # (num_envs, 2) - [steer, speed=1.0]
                    next_obs, rewards, terminates, truncates, infos = self.env.step(action_np)

                    dones = np.logical_or(terminates, truncates)

                    # Store data (2D actions with speed=1.0)
                    b_obs.append(obs)
                    b_actions.append(action_np)  # (num_envs, 2) - [steer, speed=1.0]
                    b_logprobs.append(logprob.cpu().numpy())
                    b_rewards.append(rewards)
                    b_dones.append(dones)
                    b_values.append(value.flatten().cpu().numpy())

                    obs = next_obs

                #  for logging
                if "final_info" in infos:
                    for info in info["final_info"]:
                        if info and "episode" in info:
                            ep_ret_list.append(infos["episode"]["r"])
                            ep_len_list.append(infos["episode"]["l"])

                # 3. GAE (Advantage) Calculation
                with torch.no_grad():
                    next_obs_tensor = self._process_obs(next_obs)
                    _, next_value, _ = self.policy(next_obs_tensor)
                    next_value = next_value.flatten().cpu().numpy()

                b_obs =  np.array(b_obs)
                b_actions = np.array(b_actions)
                b_logprobs = np.array(b_logprobs)
                b_rewards = np.array(b_rewards)
                b_dones = np.array(b_dones)
                b_values = np.array(b_values)

                advantages = np.zeros_like(b_rewards)
                lastgaelam = 0
                for t in reversed(range(num_steps)):
                    if t == num_steps - 1:
                        nextnonterminal = 1.0 - dones
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - b_dones[t+1]
                        nextvalues = b_values[t+1]
                    delta = b_rewards[t] + self.gamma * nextvalues * nextnonterminal - b_values[t]
                    advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * nextnonterminal * lastgaelam

                returns = advantages + b_values

                # 4. Optimization Phase
                b_obs = b_obs.reshape((-1, self.obs_dim))
                b_logprobs = b_logprobs.reshape(-1)
                b_actions = b_actions.reshape((-1, self.act_dim))
                b_advantages = advantages.reshape(-1)
                b_returns = returns.reshape(-1)
                b_values = b_values.reshape(-1)

                b_obs_tensor = self._process_obs(b_obs)
                b_logprobs_tensor = torch.tensor(b_logprobs, dtype=torch.float32, device=self.device)
                b_actions_tensor = torch.tensor(b_actions, dtype=torch.float32, device=self.device)
                b_advantages_tensor = torch.tensor(b_advantages, dtype=torch.float32, device=self.device)
                b_returns_tensor = torch.tensor(b_returns, dtype=torch.float32, device=self.device)
                b_values_tensor = torch.tensor(b_values, dtype=torch.float32, device=self.device)

                # for logging
                # self._log("charts/ep_ret_mean", np.mean(ep_ret_list), self.total_steps)
                # self._log("charts/ep_len_mean", np.mean(ep_len_list), self.total_steps)

                # TODO: calculate the advatages and returns 

                b_v_loss, b_p_loss, b_entropy = [], [], []  # for logging

                dataset_size = self.n_steps * self.num_envs
                b_inds = np.arange(dataset_size)
                minibatch_size = self.batch_size

                for epoch in range(self.epochs):
                    np.random.shuffle(b_inds)
                    for start in range(0, dataset_size, minibatch_size):
                        end = start + minibatch_size
                        mb_inds = b_inds[start:end]

                        newlogprob, entropy, newvalue = self._evaluate_actions(
                            b_obs_tensor[mb_inds], b_actions_tensor[mb_inds]
                        )

                        logratio = newlogprob - b_logprobs_tensor[mb_inds]
                        ratio = logratio.exp()

                        mb_advantages = b_advantages_tensor[mb_inds]
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                        # Policy Loss
                        pg_loss1 = -mb_advantages * ratio
                        pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        # Value Loss
                        newvalue = newvalue.view(-1)
                        v_loss = 0.5 * ((newvalue - b_returns_tensor[mb_inds]) ** 2).mean()

                        # Entropy Loss
                        entropy_loss = entropy.mean()

                        loss = pg_loss - self.ent_coef * entropy_loss + self.vf_coef * v_loss

                        self.optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                        self.optimizer.step()

                        # Append losses for logging
                        b_v_loss.append(v_loss.item())
                        b_p_loss.append(pg_loss.item())
                        b_entropy.append(entropy_loss.item())

                # TODO: update the model with PPO losses, calculated from the mini-batches

                self._log("losses/value_loss", np.mean(b_v_loss), self.total_steps)
                self._log("losses/policy_loss", np.mean(b_p_loss), self.total_steps)
                self._log("losses/entropy", np.mean(b_entropy), self.total_steps)
                self._log("charts/SPS", int(self.total_steps / (time.time() - start_time)), self.total_steps)

                if (old_total_steps // self.checkpoint_freq) < (self.total_steps // self.checkpoint_freq):
                    save_step = (self.total_steps // self.checkpoint_freq) * self.checkpoint_freq
                    self.save(f"{self.checkpoint_prefix}_{save_step}.pt")

                pbar.update(self.total_steps - old_total_steps)

                # reward & loss
                log_str = {}
                if ep_ret_list:
                    log_str["Reward"] = f"{np.mean(ep_ret_list):.2f}"
                if 'v_loss' in locals():
                    log_str["V_Loss"] = f"{v_loss.item():.4f}"

                pbar.set_postfix(log_str)

                pbar.update(self.total_steps - old_total_steps)

        print("Learning finished")

    def save(self, model_path: str):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "total_steps": self.total_steps,
                "kwargs": self.kwargs,
            },
            model_path,
        )
        print(f"Saved model to {model_path}")

    @classmethod
    def load(cls, model_path: str, vec_env: VectorEnv = None, device: Optional[str] = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        checkpoint = torch.load(model_path, map_location=device)

        kwargs = checkpoint.get("kwargs", {})

        model = cls(vec_env=vec_env, device=device, **kwargs)

        model.policy.load_state_dict(checkpoint["policy_state_dict"])
        model.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        model.total_steps = checkpoint.get("total_steps", 0)

        print(f"Loaded model from {model_path}")
        return model

    def predict(self, raw_obs: Any, deterministic: bool = False) -> np.ndarray:
        """
        Predict action with fixed speed (normalized 1.0 = max_speed).
        Policy only predicts steering (1D), speed is always 1.0 (normalized max_speed).
        Returns 2D action [steer, speed=1.0] for environment compatibility.
        """
        obs_arr = np.asarray(raw_obs)
        if obs_arr.ndim == 1:
            obs_arr = np.expand_dims(obs_arr, 0)

        obs_tensor = self._process_obs(obs_arr)
        with torch.no_grad():
            mu, _, logstd = self.policy(obs_tensor)  # mu, logstd are (batch, 1) - only steering

            std = logstd.exp()
            if deterministic:
                steer_action = mu  # (batch, 1) - only steering
            else:
                dist = Normal(mu, std)
                steer_action = dist.sample()  # (batch, 1) - only steering
            
            # Pad with fixed speed=1.0 to create 2D action
            speed_fixed = torch.ones_like(steer_action)  # (batch, 1) - speed = 1.0
            actions = torch.cat([steer_action, speed_fixed], dim=-1)  # (batch, 2) - [steer, speed]

            return self._process_act(actions)

    def _process_obs(self, scan_array: np.ndarray) -> torch.Tensor:
        """
        TODO: preprocess observations for model input
        """
        obs_tensor = torch.tensor(scan_array, dtype=torch.float32, device=self.device)
        return obs_tensor

    def _process_act(self, action_tensor: torch.Tensor) -> np.ndarray:
        """
        TODO: postprocess actions for model output
        """
        action_array = action_tensor.detach().cpu().numpy()
        return action_array

    def _log(self, tag: str, value: float, step: int):
        if self.use_wandb:
            self.wandb.log({tag: value, "global_step": step})
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)


class DPResPPO:
    def __init__(
        self,
        vec_env: VectorEnv,
        ent_coef: float,
        learning_rate: float,
        device: Optional[str] = None,
        seed: Optional[int] = None,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        checkpoint_freq: int = int(2e5),
        checkpoint_prefix: Optional[str] = None,
        writer=None,
        use_wandb=False,
        # TODO: Freely change parameters
        dp_checkpoint_path: str = None,
        obs_dim: int = 720,
        act_dim: int = 2,
        action_high: float = None,
        action_low: float = None,
    ):
        self.env = vec_env
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ent_coef = ent_coef
        self.lr = learning_rate
        self.seed = seed
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.epochs = n_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.checkpoint_freq = checkpoint_freq
        self.checkpoint_prefix = checkpoint_prefix
        self.writer = writer
        self.use_wandb = use_wandb

        """
        TODO: Freely define attributes, methods, etc.
        """

        if self.use_wandb:
            import wandb

            self.wandb = wandb

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_envs = 1 if self.env is None else self.env.num_envs

        # Load diffusion policy (handles observation stacking and action chunking internally)
        if dp_checkpoint_path:
            self.dp_policy = DiffusionPolicy.load(dp_checkpoint_path, device=self.device)
            # Get action normalization parameters from loaded policy
            self.max_steer = self.dp_policy.max_steer
            self.min_speed = self.dp_policy.min_speed
            self.max_speed = self.dp_policy.max_speed
        else:
            raise ValueError("dp_checkpoint_path must be provided")
        self.dp_policy.eval()  # Set to eval mode - we won't train it
        
        # Residual policy (outputs residual action to add to diffusion action)
        self.res_policy = ResActorCritic(self.obs_dim, self.act_dim).to(self.device)
        
        # Only optimize residual policy parameters
        self.optimizer = optim.Adam(self.res_policy.parameters(), lr=self.lr)

        self.total_steps = 0

        self.kwargs = {
            "ent_coef": ent_coef,
            "learning_rate": learning_rate,
            "seed": seed,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "n_epochs": n_epochs,
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "clip_range": clip_range,
            "vf_coef": vf_coef,
            "max_grad_norm": max_grad_norm,
            "checkpoint_freq": checkpoint_freq,
            "checkpoint_prefix": checkpoint_prefix,
            "dp_checkpoint_path": dp_checkpoint_path,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "action_high": action_high,
            "action_low": action_low,
        }

    def _select_action(self, obs_raw: np.ndarray):
        """
        Select action using diffusion policy + residual policy.
        Diffusion policy handles observation stacking internally.
        Diffusion policy handles action chunking internally (outputs from buffer).
        
        Args:
            obs_raw: Observations, shape (num_envs, obs_dim) or (obs_dim,)
        
        Returns:
            final_action: Final actions in normalized [-1, 1] space, shape (num_envs, act_dim)
            logprob: Log probabilities, shape (num_envs,)
            value: Value estimates, shape (num_envs,)
            dp_action_norm: Normalized diffusion actions, shape (num_envs, act_dim)
        """
        with torch.no_grad():
            # Handle single observation case
            is_single = obs_raw.ndim == 1
            if is_single:
                obs_raw = obs_raw.unsqueeze(0)  # (1, obs_dim)
            
            num_envs = obs_raw.shape[0]
            
            # Get diffusion policy actions (raw action space)
            # Pass all observations as a batch - diffusion policy maintains per-environment buffers
            # Shape: obs_raw is (num_envs, obs_dim)
            # env_indices automatically inferred from batch size: [0, 1, ..., num_envs-1]
            dp_actions_raw = self.dp_policy.predict(obs_raw, deterministic=True)  # (num_envs, act_dim)
            
            # Ensure correct shape
            if dp_actions_raw.ndim == 1:
                dp_actions_raw = dp_actions_raw.reshape(1, -1)  # (1, act_dim)
            elif dp_actions_raw.shape[0] != num_envs:
                # Handle case where batch dimension might be different
                dp_actions_raw = dp_actions_raw.reshape(num_envs, -1)
            
            # Normalize diffusion actions to [-1, 1] for residual policy
            dp_actions_norm = self._normalize_action(dp_actions_raw)  # (num_envs, act_dim)
            
            # Convert to tensors for residual policy
            obs_tensor = torch.tensor(obs_raw, dtype=torch.float32, device=self.device)  # (num_envs, obs_dim)
            dp_action_norm_tensor = torch.tensor(dp_actions_norm, dtype=torch.float32, device=self.device)  # (num_envs, act_dim)
            
            # Residual policy predicts residual action in normalized space (additive)
            mu, value, logstd = self.res_policy(obs_tensor, dp_action_norm_tensor)  # All (num_envs, ...)
            
            std = logstd.exp()
            dist = Normal(mu, std)
            
            # Sample residual action in normalized space
            residual_action = dist.sample()  # (num_envs, act_dim)
            logprob = dist.log_prob(residual_action).sum(-1)  # (num_envs,)
            
            # Final action = diffusion action + residual action (both in normalized space)
            final_action = dp_action_norm_tensor + residual_action  # (num_envs, act_dim)
            
            # Clip to valid normalized range [-1, 1]
            final_action = torch.clamp(final_action, -1.0, 1.0)
            
        return final_action, logprob, value, dp_action_norm_tensor

    def _evaluate_actions(self, obs_tensor: torch.Tensor, dp_actions_tensor: torch.Tensor, final_actions_tensor: torch.Tensor):
        """
        Evaluate actions given observations, diffusion actions, and final actions.
        Computes logprob, entropy, and value for the residual policy.
        """
        # Residual = final - diffusion
        residual_actions = final_actions_tensor - dp_actions_tensor
        
        mu, value, logstd = self.res_policy(obs_tensor, dp_actions_tensor)
        
        std = logstd.exp()
        dist = Normal(mu, std)
        
        logprob = dist.log_prob(residual_actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        
        return logprob, entropy, value

    def _normalize_action(self, action_raw: np.ndarray) -> np.ndarray:
        """
        Normalize raw actions to [-1, 1] range as expected by wrapper.
        
        Args:
            action_raw: Raw actions, shape (..., 2) with [steer, speed]
                steer: [-max_steer, max_steer]
                speed: [min_speed, max_speed]
        
        Returns:
            action_normalized: Normalized actions in [-1, 1] range
        """
        action_raw = np.asarray(action_raw)
        original_shape = action_raw.shape
        action_raw = action_raw.reshape(-1, 2)
        
        # Normalize steer: [-max_steer, max_steer] -> [-1, 1]
        steer_normalized = action_raw[:, 0] / self.max_steer
        
        # Normalize speed: [min_speed, max_speed] -> [-1, 1]
        speed_normalized = 2.0 * (action_raw[:, 1] - self.min_speed) / (self.max_speed - self.min_speed) - 1.0
        
        action_normalized = np.stack([steer_normalized, speed_normalized], axis=1)
        return action_normalized.reshape(original_shape)
    
    def _denormalize_action(self, action_normalized: np.ndarray) -> np.ndarray:
        """
        Denormalize actions from [-1, 1] to raw action space.
        
        Args:
            action_normalized: Normalized actions in [-1, 1], shape (..., 2)
        
        Returns:
            action_raw: Raw actions
        """
        action_normalized = np.asarray(action_normalized)
        original_shape = action_normalized.shape
        action_normalized = action_normalized.reshape(-1, 2)
        
        # Denormalize steer: [-1, 1] -> [-max_steer, max_steer]
        steer_raw = action_normalized[:, 0] * self.max_steer
        
        # Denormalize speed: [-1, 1] -> [min_speed, max_speed]
        speed_raw = (action_normalized[:, 1] + 1.0) / 2.0 * (self.max_speed - self.min_speed) + self.min_speed
        
        action_raw = np.stack([steer_raw, speed_raw], axis=1)
        return action_raw.reshape(original_shape)

    def learn(self, total_timesteps: int):
        # Reset diffusion policy buffers at start of training
        self.dp_policy.reset_buffer()
        
        obs, _ = self.env.reset()
        obs = np.array(obs)
        if obs.ndim == 1:
            obs = np.expand_dims(obs, 0)

        """
        TODO: train the agent using PPO algorithm
        (e.g.: collect rollouts into a buffer, compute GAE and losses, 
        perform minibatch updates, optimize the networks... etc.)
        """

        start_time = time.time()
        with tqdm(total=total_timesteps, ncols=100) as pbar:
            while self.total_steps < total_timesteps:
                old_total_steps = self.total_steps

                num_steps = self.n_steps
                # TODO: init rollout
                
                # 1. Rollout buffer initialization
                b_obs = []
                b_logprobs = []
                b_actions = []
                b_res_actions = []
                b_dp_actions = []
                b_rewards = []
                b_dones = []
                b_values = []

                # for logging
                ep_ret_list, ep_len_list = [], []

                # 2. Rollout Phase
                for step in range(num_steps):
                    # TODO: do rollout

                    # for logging
                    # if "episode" in infos:
                    #     env_dones = infos.get("_episode", [])
                    #     for i, done in enumerate(env_dones):
                    #         if done:
                    #             ep_ret_list.append(infos["episode"]["r"][i])
                    #             ep_len_list.append(infos["episode"]["l"][i])

                    # obs = np.array(next_obs)
                    # self.total_steps += self.num_envs
                    # if self.total_steps >= total_timesteps:
                    #     break

                    self.total_steps += self.num_envs

                    # Get action (returns normalized actions in [-1, 1])
                    action, logprob, value, dp_action = self._select_action(obs)
                    res_action = action - dp_action  # For logging purposes

                    # Convert action to numpy and ensure correct shape for env.step
                    action_np = action.cpu().numpy()
                    if action_np.ndim == 1:
                        action_np = action_np.reshape(1, -1)  # (1, act_dim)
                    # action_np should be (num_envs, act_dim) which matches env action space

                    # Step env (wrapper expects normalized actions in [-1, 1])
                    next_obs, rewards, terminates, truncates, infos = self.env.step(action_np)

                    dones = np.logical_or(terminates, truncates)

                    # Reset diffusion policy buffers for terminated episodes only
                    # Now supports per-environment buffer resets
                    terminated_env_indices = np.where(dones)[0].tolist()
                    if terminated_env_indices:
                        self.dp_policy.reset_buffer(env_indices=terminated_env_indices)

                    # Store data
                    b_obs.append(obs)
                    b_actions.append(action.cpu().numpy())
                    b_dp_actions.append(dp_action.cpu().numpy())
                    b_res_actions.append(res_action.cpu().numpy())
                    b_logprobs.append(logprob.cpu().numpy())
                    b_rewards.append(rewards)
                    b_dones.append(dones)
                    b_values.append(value.flatten().cpu().numpy())

                    # Log episode statistics
                    if "final_info" in infos:
                        for info in infos["final_info"]:
                            if info is not None and "episode" in info:
                                ep_ret_list.append(info["episode"]["r"])
                                ep_len_list.append(info["episode"]["l"])

                    obs = next_obs

                # 3. GAE (Advantage) Calculation
                with torch.no_grad():
                    next_obs_tensor = self._process_obs(next_obs)
                    next_value = self.res_policy.get_value(next_obs_tensor)
                    next_value = next_value.flatten().cpu().numpy()

                b_obs =  np.array(b_obs)
                b_actions = np.array(b_actions)
                b_dp_actions = np.array(b_dp_actions)
                b_res_actions = np.array(b_res_actions)
                b_logprobs = np.array(b_logprobs)
                b_rewards = np.array(b_rewards)
                b_dones = np.array(b_dones)
                b_values = np.array(b_values)

                advantages = np.zeros_like(b_rewards)
                lastgaelam = 0
                for t in reversed(range(num_steps)):
                    if t == num_steps - 1:
                        # Use the dones from the last step of the rollout (stored in b_dones)
                        nextnonterminal = 1.0 - b_dones[-1]
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - b_dones[t+1]
                        nextvalues = b_values[t+1]
                    delta = b_rewards[t] + self.gamma * nextvalues * nextnonterminal - b_values[t]
                    advantages[t] = lastgaelam = delta + self.gamma * self.gae_lambda * nextnonterminal * lastgaelam

                returns = advantages + b_values

                # 4. Optimization Phase
                b_obs = b_obs.reshape((-1, self.obs_dim))
                b_logprobs = b_logprobs.reshape(-1)
                b_actions = b_actions.reshape((-1, self.act_dim))
                b_dp_actions = b_dp_actions.reshape((-1, self.act_dim))
                b_res_actions = b_res_actions.reshape((-1, self.act_dim))
                b_advantages = advantages.reshape(-1)
                b_returns = returns.reshape(-1)
                b_values = b_values.reshape(-1)

                b_obs_tensor = self._process_obs(b_obs)
                b_logprobs_tensor = torch.tensor(b_logprobs, dtype=torch.float32, device=self.device)
                b_actions_tensor = torch.tensor(b_actions, dtype=torch.float32, device=self.device)
                b_dp_actions_tensor = torch.tensor(b_dp_actions, dtype=torch.float32, device=self.device)
                b_res_actions_tensor = torch.tensor(b_res_actions, dtype=torch.float32, device=self.device)
                b_advantages_tensor = torch.tensor(b_advantages, dtype=torch.float32, device=self.device)
                b_returns_tensor = torch.tensor(b_returns, dtype=torch.float32, device=self.device)
                b_values_tensor = torch.tensor(b_values, dtype=torch.float32, device=self.device)

                # for logging
                # self._log("charts/ep_ret_mean", np.mean(ep_ret_list), self.total_steps)
                # self._log("charts/ep_len_mean", np.mean(ep_len_list), self.total_steps)

                # TODO: calculate the advatages and returns 

                b_v_loss, b_p_loss, b_entropy = [], [], []  # for logging

                dataset_size = self.n_steps * self.num_envs
                b_inds = np.arange(dataset_size)
                minibatch_size = self.batch_size

                for epoch in range(self.epochs):
                    np.random.shuffle(b_inds)
                    for start in range(0, dataset_size, minibatch_size):
                        end = start + minibatch_size
                        mb_inds = b_inds[start:end]

                        newlogprob, entropy, newvalue = self._evaluate_actions(
                            b_obs_tensor[mb_inds], b_dp_actions_tensor[mb_inds], b_actions_tensor[mb_inds]
                        )

                        logratio = newlogprob - b_logprobs_tensor[mb_inds]
                        ratio = logratio.exp()

                        mb_advantages = b_advantages_tensor[mb_inds]
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                        # Policy Loss
                        pg_loss1 = -mb_advantages * ratio
                        pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        # Value Loss
                        newvalue = newvalue.view(-1)
                        v_loss = 0.5 * ((newvalue - b_returns_tensor[mb_inds]) ** 2).mean()

                        # Entropy Loss
                        entropy_loss = entropy.mean()

                        loss = pg_loss - self.ent_coef * entropy_loss + self.vf_coef * v_loss

                        self.optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(self.res_policy.parameters(), self.max_grad_norm)
                        self.optimizer.step()

                        # Append losses for logging
                        b_v_loss.append(v_loss.item())
                        b_p_loss.append(pg_loss.item())
                        b_entropy.append(entropy_loss.item())

                # TODO: update the model with PPO losses, calculated from the mini-batches

                self._log("losses/value_loss", np.mean(b_v_loss), self.total_steps)
                self._log("losses/policy_loss", np.mean(b_p_loss), self.total_steps)
                self._log("losses/entropy", np.mean(b_entropy), self.total_steps)
                self._log("charts/SPS", int(self.total_steps / (time.time() - start_time)), self.total_steps)

                # Log episode statistics if available
                if ep_ret_list:
                    self._log("charts/ep_ret_mean", np.mean(ep_ret_list), self.total_steps)
                    self._log("charts/ep_len_mean", np.mean(ep_len_list), self.total_steps)

                if (old_total_steps // self.checkpoint_freq) < (self.total_steps // self.checkpoint_freq):
                    save_step = (self.total_steps // self.checkpoint_freq) * self.checkpoint_freq
                    self.save(f"{self.checkpoint_prefix}_{save_step}.pt")

                pbar.update(self.total_steps - old_total_steps)

                # reward & loss
                log_str = {}
                if ep_ret_list:
                    log_str["Reward"] = f"{np.mean(ep_ret_list):.2f}"
                    log_str["EpLen"] = f"{np.mean(ep_len_list):.1f}"
                if 'v_loss' in locals():
                    log_str["V_Loss"] = f"{v_loss.item():.4f}"

                pbar.set_postfix(log_str)

        print("Learning finished")

    def save(self, model_path: str):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(
            {
                "dp_policy_state_dict": self.dp_policy.state_dict(),
                "res_policy_state_dict": self.res_policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "total_steps": self.total_steps,
                "kwargs": self.kwargs,
            },
            model_path,
        )
        print(f"Saved model to {model_path}")

    @classmethod
    def load(cls, model_path: str, vec_env: VectorEnv = None, device: Optional[str] = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        checkpoint = torch.load(model_path, map_location=device)

        kwargs = checkpoint.get("kwargs", {})

        model = cls(vec_env=vec_env, device=device, **kwargs)

        model.dp_policy.load_state_dict(checkpoint["dp_policy_state_dict"])
        model.res_policy.load_state_dict(checkpoint["res_policy_state_dict"])
        model.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        model.total_steps = checkpoint.get("total_steps", 0)

        print(f"Loaded model from {model_path}")
        return model

    def predict(self, raw_obs: Any, deterministic: bool = True) -> np.ndarray:
        """
        Predict action from raw observation. Returns raw actions for inference/evaluation.
        Used during evaluation (query_callback) where RCCarWrapper expects raw actions.
        
        Note: During training, learn() uses _select_action() which returns normalized actions
        for RCCarEnvTrainWrapper. This predict() method is for inference only.
        
        Args:
            raw_obs: Raw observation, shape (obs_dim,) or (1, obs_dim)
            deterministic: Whether to use deterministic (mean) or stochastic policy
        
        Returns:
            action: Raw action, shape (1, act_dim) with:
                steer: [-max_steer, max_steer]
                speed: [min_speed, max_speed]
        """
        with torch.no_grad():
            # Handle single observation
            is_single = not isinstance(raw_obs, np.ndarray) or raw_obs.ndim == 1
            if is_single:
                obs_input = raw_obs if isinstance(raw_obs, np.ndarray) else np.array(raw_obs)
                if obs_input.ndim == 1:
                    obs_input = obs_input.reshape(1, -1)  # (1, obs_dim)
            else:
                obs_input = raw_obs
            
            # Get diffusion policy action (raw action space)
            dp_action_raw = self.dp_policy.predict(obs_input[0] if is_single else obs_input, deterministic=True)
            if dp_action_raw.ndim == 1:
                dp_action_raw = dp_action_raw.reshape(1, -1)  # (1, act_dim)
            
            # Normalize diffusion action to [-1, 1] for residual policy
            dp_action_norm = self._normalize_action(dp_action_raw)  # (1, act_dim) or (num_envs, act_dim)
            
            # Convert to tensors
            obs_tensor = torch.tensor(obs_input, dtype=torch.float32, device=self.device)
            dp_action_norm_tensor = torch.tensor(dp_action_norm, dtype=torch.float32, device=self.device)
            
            # Residual policy (works in normalized space)
            mu, _, logstd = self.res_policy(obs_tensor, dp_action_norm_tensor)
            
            std = logstd.exp()
            if deterministic:
                res_actions_norm = mu
            else:
                dist = Normal(mu, std)
                res_actions_norm = dist.sample()
            
            # Final action = diffusion + residual (both in normalized space)
            actions_norm = dp_action_norm_tensor + res_actions_norm
            actions_norm = torch.clamp(actions_norm, -1.0, 1.0)  # Clip to valid normalized range
            
            # Convert normalized actions to numpy
            actions_norm_np = actions_norm.cpu().numpy()
            
            # Denormalize to raw action space for inference
            actions_raw = self._denormalize_action(actions_norm_np)
            
            return actions_raw

    def _process_obs(self, scan_array: np.ndarray) -> torch.Tensor:
        """
        TODO: preprocess observations for model input
        """
        obs_tensor = torch.tensor(scan_array, dtype=torch.float32, device=self.device)
        return obs_tensor

    def _process_act(self, action_tensor: torch.Tensor) -> np.ndarray:
        """
        TODO: postprocess actions for model output
        """
        action_array = action_tensor.detach().cpu().numpy()
        return action_array

    def _log(self, tag: str, value: float, step: int):
        if self.use_wandb:
            self.wandb.log({tag: value, "global_step": step})
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)


class DSRL:
    def __init__(
        self,
        vec_env: VectorEnv,
        device: Optional[str] = None,
        seed: Optional[int] = None,
        checkpoint_freq: int = int(2e5),
        checkpoint_prefix: Optional[str] = None,
        writer=None,
        use_wandb=False,
        # DSRL specific parameters
        dp_checkpoint_path: str = None,
        obs_dim: int = 720,
        act_dim: int = 2,
        obs_horizon: int = 2,
        pred_horizon: int = 8,
        act_horizon: int = 4,
        # Training parameters
        buffer_size: int = 500_000,
        buffer_device: str = "cpu",  # "cpu" or "cuda"
        batch_size: int = 256,
        learning_starts: int = 4_000,
        training_freq: int = 512,
        utd: float = 0.5,  # update to data ratio
        gamma: float = 0.99,
        tau: float = 0.005,
        noise_actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        noise_critic_lr: float = 3e-4,
        noise_action_scale: float = 2.0,
        policy_frequency: int = 4,
        noise_critic_frequency: int = 2,
        target_network_frequency: int = 1,
        autotune: bool = True,
        target_entropy: Optional[float] = None,
        alpha: float = 0.0,
        clip_grad: bool = True,
        max_grad_norm: float = 1.0,
        bootstrap_at_done: str = "never",  # "never", "always", or "truncated"
        noise_critic_target: str = "critic",  # "critic" or "critic_target"
        no_entropy: bool = False,
        clip_entropy: bool = True,
        clip_entropy_value: float = 0.0,
        action_high: float = None,
        action_low: float = None,
    ):
        self.env = vec_env
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = seed
        self.checkpoint_freq = checkpoint_freq
        self.checkpoint_prefix = checkpoint_prefix
        self.writer = writer
        self.use_wandb = use_wandb

        if self.use_wandb:
            import wandb
            self.wandb = wandb

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.act_horizon = act_horizon
        self.num_envs = 1 if self.env is None else self.env.num_envs

        # Load pretrained diffusion policy (optional - can be loaded from checkpoint later)
        self.dp_policy = None
        self.dp_checkpoint_path = dp_checkpoint_path
        
        if dp_checkpoint_path:
            try:
                self._load_dp_policy(dp_checkpoint_path)
            except Exception as e:
                print(f"Warning: Could not load dp_policy from {dp_checkpoint_path}: {e}")
                print("dp_policy will need to be loaded from checkpoint or provided later")
        
        # If dp_policy is not loaded, use fallback values (will be set from checkpoint if loading)
        # These will be overwritten when dp_policy is loaded from checkpoint
        if self.dp_policy is None:
            # Use fallback values - these should be provided via kwargs when loading from checkpoint
            # For now, use the provided parameters as fallbacks
            self.max_steer = None
            self.min_speed = None
            self.max_speed = None
            self.dp_obs_dim = obs_dim  # Fallback to obs_dim
            self.dp_obs_horizon = obs_horizon  # Fallback to obs_horizon
            self.dp_pred_horizon = pred_horizon  # Fallback to pred_horizon
            # act_horizon is already set above
        else:
            # dp_policy loaded successfully, parameters already set in _load_dp_policy
            pass

        # Initialize networks
        self.noise_actor = NoiseActor(
            obs_dim=self.dp_obs_dim,
            act_dim=self.act_dim,
            obs_horizon=self.dp_obs_horizon,
            pred_horizon=self.dp_pred_horizon,
            noise_action_scale=noise_action_scale
        ).to(self.device)
        
        self.noise_critic1 = NoiseCritic(
            obs_dim=self.dp_obs_dim,
            act_dim=self.act_dim,
            obs_horizon=self.dp_obs_horizon,
            pred_horizon=self.dp_pred_horizon
        ).to(self.device)
        
        self.noise_critic2 = NoiseCritic(
            obs_dim=self.dp_obs_dim,
            act_dim=self.act_dim,
            obs_horizon=self.dp_obs_horizon,
            pred_horizon=self.dp_pred_horizon
        ).to(self.device)
        
        self.critic1 = Critic(
            obs_dim=self.dp_obs_dim,
            act_dim=self.act_dim,
            obs_horizon=self.dp_obs_horizon,
            act_horizon=self.act_horizon
        ).to(self.device)
        
        self.critic2 = Critic(
            obs_dim=self.dp_obs_dim,
            act_dim=self.act_dim,
            obs_horizon=self.dp_obs_horizon,
            act_horizon=self.act_horizon
        ).to(self.device)
        
        # Target networks
        self.critic1_target = Critic(
            obs_dim=self.dp_obs_dim,
            act_dim=self.act_dim,
            obs_horizon=self.dp_obs_horizon,
            act_horizon=self.act_horizon
        ).to(self.device)
        
        self.critic2_target = Critic(
            obs_dim=self.dp_obs_dim,
            act_dim=self.act_dim,
            obs_horizon=self.dp_obs_horizon,
            act_horizon=self.act_horizon
        ).to(self.device)
        
        # Initialize target networks
        self.critic1_target.load_state_dict(self.critic1.state_dict())
        self.critic2_target.load_state_dict(self.critic2.state_dict())

        # Optimizers
        self.noise_actor_optimizer = optim.Adam(self.noise_actor.parameters(), lr=noise_actor_lr)
        self.critic_optimizer = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=critic_lr
        )
        self.noise_critic_optimizer = optim.Adam(
            list(self.noise_critic1.parameters()) + list(self.noise_critic2.parameters()),
            lr=noise_critic_lr
        )

        # Entropy tuning
        self.autotune = autotune
        if autotune:
            if target_entropy is None:
                target_entropy = -torch.prod(torch.Tensor([pred_horizon * act_dim]).to(self.device)).item()
            self.target_entropy = target_entropy
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=noise_actor_lr)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = alpha
            self.log_alpha = None
            self.alpha_optimizer = None
            self.target_entropy = None

        # Training parameters
        self.buffer_size = buffer_size
        self.buffer_device = buffer_device
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.training_freq = training_freq
        self.utd = utd
        self.gamma = gamma
        self.tau = tau
        self.policy_frequency = policy_frequency
        self.noise_critic_frequency = noise_critic_frequency
        self.target_network_frequency = target_network_frequency
        self.clip_grad = clip_grad
        self.max_grad_norm = max_grad_norm
        self.bootstrap_at_done = bootstrap_at_done
        self.noise_critic_target = noise_critic_target
        self.no_entropy = no_entropy
        self.clip_entropy = clip_entropy
        self.clip_entropy_value = clip_entropy_value
        
        # Calculate grad_steps_per_iteration from utd
        self.grad_steps_per_iteration = int(self.training_freq * self.utd)

        # Initialize replay buffer with pre-allocated tensors
        obs_shape = (self.dp_obs_horizon, self.dp_obs_dim)
        action_chunk_dim = self.act_horizon * self.act_dim
        buffer_storage_device = torch.device(buffer_device)
        self.replay_buffer = ReplayBuffer(
            num_envs=self.num_envs,
            buffer_size=buffer_size,
            obs_shape=obs_shape,
            action_chunk_dim=action_chunk_dim,
            storage_device=buffer_storage_device,
            sample_device=self.device
        )

        # Observation history buffers for each environment
        self.obs_history_buffers = [deque(maxlen=self.dp_obs_horizon) for _ in range(self.num_envs)]

        self.total_steps = 0
        self.global_update = 0

        self.kwargs = {
            "dp_checkpoint_path": dp_checkpoint_path,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "obs_horizon": obs_horizon,
            "pred_horizon": pred_horizon,
            "act_horizon": self.act_horizon,
            # Store dp_policy parameters if available (for loading without dp_checkpoint_path)
            "max_steer": getattr(self, "max_steer", None),
            "min_speed": getattr(self, "min_speed", None),
            "max_speed": getattr(self, "max_speed", None),
            "dp_obs_dim": getattr(self, "dp_obs_dim", obs_dim),
            "dp_obs_horizon": getattr(self, "dp_obs_horizon", obs_horizon),
            "dp_pred_horizon": getattr(self, "dp_pred_horizon", pred_horizon),
            "buffer_size": buffer_size,
            "buffer_device": buffer_device,
            "batch_size": batch_size,
            "learning_starts": learning_starts,
            "training_freq": training_freq,
            "utd": utd,
            "gamma": gamma,
            "tau": tau,
            "noise_actor_lr": noise_actor_lr,
            "critic_lr": critic_lr,
            "noise_critic_lr": noise_critic_lr,
            "noise_action_scale": noise_action_scale,
            "policy_frequency": policy_frequency,
            "noise_critic_frequency": noise_critic_frequency,
            "target_network_frequency": target_network_frequency,
            "autotune": autotune,
            "target_entropy": target_entropy,
            "alpha": alpha,
            "clip_grad": clip_grad,
            "max_grad_norm": max_grad_norm,
            "bootstrap_at_done": bootstrap_at_done,
            "noise_critic_target": noise_critic_target,
            "no_entropy": no_entropy,
            "clip_entropy": clip_entropy,
            "clip_entropy_value": clip_entropy_value,
            "action_high": action_high,
            "action_low": action_low,
        }
    
    def _load_dp_policy(self, dp_checkpoint_path: str=None, checkpoint: dict=None):
        """Load diffusion policy and extract parameters."""
        self.dp_policy = DiffusionPolicy.load(model_path=dp_checkpoint_path, checkpoint=checkpoint, device=self.device)
        self.dp_policy.eval()  # Freeze diffusion policy
        for param in self.dp_policy.parameters():
            param.requires_grad = False
        # Get action normalization parameters
        self.max_steer = self.dp_policy.max_steer
        self.min_speed = self.dp_policy.min_speed
        self.max_speed = self.dp_policy.max_speed
        # Get diffusion policy parameters
        self.dp_obs_dim = self.dp_policy.obs_dim
        self.dp_obs_horizon = self.dp_policy.obs_horizon
        self.dp_pred_horizon = self.dp_policy.pred_horizon
        self.act_horizon = self.dp_policy.output_horizon  # Use output_horizon as act_horizon

    def _get_obs_seq_batch(self, obs_raw: np.ndarray) -> np.ndarray:
        """Get observation sequences for all environments in batch, managing history buffers."""
        if self.dp_policy is None:
            raise ValueError("dp_policy is not loaded. Please load dp_policy before using this method.")
        
        # Handle single observation
        if obs_raw.ndim == 1:
            obs_raw = obs_raw.reshape(1, -1)
        
        num_envs = obs_raw.shape[0]
        
        # Batch preprocess all observations
        obs_processed_batch = self.dp_policy.preprocess_obs(obs_raw)  # (num_envs, obs_dim)
        
        # Update history buffers and collect sequences
        obs_seqs = []
        for i in range(num_envs):
            obs_processed = obs_processed_batch[i]
            
            # Update history buffer
            self.obs_history_buffers[i].append(obs_processed)
            
            # Pad if needed
            while len(self.obs_history_buffers[i]) < self.dp_obs_horizon:
                self.obs_history_buffers[i].appendleft(obs_processed)
            
            # Return sequence
            obs_seq = np.array(list(self.obs_history_buffers[i]))  # (obs_horizon, obs_dim)
            obs_seqs.append(obs_seq)
        
        return np.array(obs_seqs)  # (num_envs, obs_horizon, obs_dim)

    def _select_action(self, obs_raw: np.ndarray, deterministic: bool = False):
        """Select action using noise actor + diffusion policy. Returns normalized actions in [-1, 1]."""
        if self.dp_policy is None:
            raise ValueError("dp_policy is not loaded. Please load dp_policy before using this method.")
        
        # Handle batch
        is_single = obs_raw.ndim == 1
        if is_single:
            obs_raw = obs_raw.reshape(1, -1)
        
        # Get observation sequences for all environments in batch
        obs_seqs = self._get_obs_seq_batch(obs_raw)  # (num_envs, obs_horizon, obs_dim)
        
        # Convert to tensor for batch processing
        obs_seq_tensor = torch.from_numpy(obs_seqs).float().to(self.device)  # (num_envs, obs_horizon, obs_dim)
        
        # Batch generate noise from actor
        with torch.no_grad():
            if deterministic:
                noise = self.noise_actor.get_eval_action(obs_seq_tensor)  # (num_envs, pred_horizon, act_dim)
            else:
                noise, _ = self.noise_actor.get_action(obs_seq_tensor)  # (num_envs, pred_horizon, act_dim)
            
            # Batch get actions from diffusion policy (returns normalized actions in [-1, 1])
            action_chunk = self.dp_policy.get_action(obs_seq_tensor, initial_noise=noise)  # (num_envs, output_horizon, act_dim)
            actions = action_chunk[:, 0].cpu().numpy()  # Take first action (num_envs, act_dim)
        
        # Actions are already normalized in [-1, 1] range, return as-is
        if is_single:
            return actions[0]
        return actions

    def _get_action_and_log_prob(self, obs_seq: torch.Tensor):
        """Get action chunk and log probability for training."""
        if self.dp_policy is None:
            raise ValueError("dp_policy is not loaded. Please load dp_policy before using this method.")
        
        # Sample noise from actor
        noise, noise_log_prob = self.noise_actor.get_action(obs_seq)  # noise: (B, pred_horizon, act_dim)
        
        # Get action chunk from diffusion policy
        action_chunk = self.dp_policy.get_action(obs_seq, initial_noise=noise)  # (B, act_horizon, act_dim)
        
        # Flatten action chunk for critic
        action_chunk_flat = action_chunk.flatten(start_dim=1)  # (B, act_horizon * act_dim)
        
        return action_chunk_flat, noise_log_prob, noise

    def _update_target_networks(self, tau):
        """Update target networks with soft update."""
        for param, target_param in zip(self.critic1.parameters(), self.critic1_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)
        for param, target_param in zip(self.critic2.parameters(), self.critic2_target.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    def learn(self, total_timesteps: int):
        """Train the DSRL agent."""
        if self.dp_policy is None:
            raise ValueError("dp_policy is not loaded. Please load dp_policy before training.")
        
        from gymnasium import spaces
        
        obs, _ = self.env.reset()
        obs = np.array(obs)
        if obs.ndim == 1:
            obs = np.expand_dims(obs, 0)
        
        # Get observation sequences and convert to tensor
        obs_seqs = self._get_obs_seq_batch(obs)  # (num_envs, obs_horizon, obs_dim)
        obs = torch.from_numpy(obs_seqs).float().to(self.device)  # (num_envs, obs_horizon, obs_dim)
        
        # Reset observation history
        self.obs_history_buffers = [deque(maxlen=self.dp_obs_horizon) for _ in range(self.num_envs)]
        
        # Action chunking: shared queue and torch tensor histories
        action_queue = []  # Shared across all environments
        action_history = []  # List of torch tensors
        obs_history = []  # List of torch tensors
        reward_history = []  # List of torch tensors
        done_history = []  # List of torch tensors
        
        learning_has_started = False
        
        start_time = time.time()
        with tqdm(total=total_timesteps, ncols=100) as pbar:
            while self.total_steps < total_timesteps:
                old_total_steps = self.total_steps
                
                # Collect rollouts
                for local_step in range(self.training_freq):
                    self.total_steps += self.num_envs
                    
                    # Generate action chunk from agent
                    if len(action_queue) == 0:
                        if not learning_has_started:
                            # Random noise for initial exploration - match batch size
                            num_envs = obs.shape[0]
                            noise = torch.randn((num_envs, self.dp_pred_horizon, self.act_dim), device=self.device) * self.noise_actor.action_scale[0].item()
                            action_chunk = self.dp_policy.get_action(obs, initial_noise=noise)  # (num_envs, act_horizon, act_dim)
                        else:
                            # Use noise actor
                            with torch.no_grad():
                                noise, _ = self.noise_actor.get_action(obs)  # (num_envs, pred_horizon, act_dim)
                                action_chunk = self.dp_policy.get_action(obs, initial_noise=noise)  # (num_envs, act_horizon, act_dim)
                        
                        # Split into individual actions
                        action_queue = [action_chunk[:, i] for i in range(self.act_horizon)]
                    
                    actions = action_queue.pop(0)  # (num_envs, act_dim) - already on device
                    actions_np = actions.cpu().numpy()  # Convert to numpy for env.step
                    
                    # Step environment with normalized actions
                    next_obs_raw, rewards, terminates, truncates, infos = self.env.step(actions_np)
                    next_obs_raw = np.array(next_obs_raw)
                    if next_obs_raw.ndim == 1:
                        next_obs_raw = np.expand_dims(next_obs_raw, 0)
                    
                    # Convert rewards and dones t   o tensors
                    rewards = torch.from_numpy(rewards).float().to(self.device)
                    terminates = torch.from_numpy(terminates).bool().to(self.device)
                    truncates = torch.from_numpy(truncates).bool().to(self.device)
                    dones = terminates | truncates
                    
                    # Get next observation sequences
                    next_obs_seqs = self._get_obs_seq_batch(next_obs_raw)  # (num_envs, obs_horizon, obs_dim)
                    next_obs = torch.from_numpy(next_obs_seqs).float().to(self.device)  # (num_envs, obs_horizon, obs_dim)
                    
                    # Update histories
                    if len(action_history) == self.act_horizon:
                        action_history.pop(0)
                        obs_history.pop(0)
                        reward_history.pop(0)
                        done_history.pop(0)
                    
                    action_history.append(actions.clone())
                    obs_history.append(obs.clone())
                    reward_history.append(rewards.clone())
                    done_history.append(dones.clone())
                    
                    # Handle bootstrap logic
                    real_next_obs = next_obs.clone()
                    if self.bootstrap_at_done == 'never':
                        need_final_obs = torch.ones_like(terminates, dtype=torch.bool)
                        stop_bootstrap = truncates | terminates
                    elif self.bootstrap_at_done == 'always':
                        need_final_obs = truncates | terminates
                        stop_bootstrap = torch.zeros_like(terminates, dtype=torch.bool)
                    else:  # bootstrap at truncated
                        need_final_obs = truncates & (~terminates)
                        stop_bootstrap = terminates
                    
                    # Note: RCCarWrapper doesn't provide final_info/final_observation like ManiSkill
                    # We use the current next_obs as real_next_obs
                    # The environment automatically resets when done, so next_obs is already the reset observation
                    
                    # Store in replay buffer when history is full
                    if len(action_history) == self.act_horizon:
                        # Stack actions into chunk and flatten
                        real_action_chunk = torch.stack(action_history, dim=1).flatten(start_dim=1)  # (num_envs, act_horizon * act_dim)
                        real_obs = obs_history[0]  # (num_envs, obs_horizon, obs_dim)
                        real_rewards = torch.stack(reward_history, dim=1).sum(dim=1)  # (num_envs,)
                        
                        # Add to replay buffer (handles device transfer internally)
                        self.replay_buffer.add(real_obs, real_next_obs, real_action_chunk, real_rewards, stop_bootstrap.float())
                    
                    # Reset histories when any environment ends
                    # In SyncVectorEnv, when an environment is done, it automatically resets
                    # We clear all histories when any environment resets (matching dsrl_example.py behavior)
                    any_done = dones.any().item() if isinstance(dones, torch.Tensor) else dones.any()
                    if any_done:
                        # Clear action queue and all histories (shared across environments)
                        action_queue = []
                        action_history = []
                        obs_history = []
                        reward_history = []
                        done_history = []
                        
                        # Clear observation history buffers for done environments
                        if isinstance(dones, torch.Tensor):
                            done_indices = torch.where(dones)[0].cpu().numpy().tolist()
                        else:
                            done_indices = np.where(dones)[0].tolist()
                        
                        for i in done_indices:
                            if i < len(self.obs_history_buffers):
                                self.obs_history_buffers[i].clear()
                    
                    obs = next_obs
                    learning_has_started = self.total_steps >= self.learning_starts
                    
                    if self.total_steps >= total_timesteps:
                        break
                
                # Training
                if self.total_steps < self.learning_starts or len(self.replay_buffer) < self.batch_size:
                    pbar.update(self.num_envs * self.training_freq)
                    continue
                
                # Initialize loss variables for logging
                critic1_loss = torch.tensor(0.0)
                critic2_loss = torch.tensor(0.0)
                critic_loss = torch.tensor(0.0)
                noise_critic1_loss = torch.tensor(0.0)
                noise_critic2_loss = torch.tensor(0.0)
                noise_critic_loss = torch.tensor(0.0)
                noise_actor_loss = torch.tensor(0.0)
                alpha_loss = None
                mean_log_probs = 0.0
                
                # Multiple gradient steps per iteration (utd ratio)
                for local_update in range(self.grad_steps_per_iteration):
                    self.global_update += 1
                    
                    # Sample batch from replay buffer
                    data = self.replay_buffer.sample(self.batch_size)
                    
                    # Train Critics (SAC-style)
                    with torch.no_grad():
                        # Sample next actions using current noise actor
                        next_actions, next_log_probs, _ = self._get_action_and_log_prob(data.next_obs)
                        
                        # Compute target Q values
                        target_q1 = self.critic1_target(data.next_obs, next_actions)
                        target_q2 = self.critic2_target(data.next_obs, next_actions)
                        if self.no_entropy:
                            min_target_q = torch.min(target_q1, target_q2)
                        elif self.clip_entropy:
                            min_target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs.clamp(min=-self.clip_entropy_value, max=self.clip_entropy_value)
                        else:
                            min_target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
                        target_q_value = data.rewards.unsqueeze(-1) + (1 - data.dones.unsqueeze(-1)) * self.gamma * min_target_q
                    
                    # Update Critics
                    current_q1 = self.critic1(data.obs, data.actions)
                    current_q2 = self.critic2(data.obs, data.actions)
                    critic1_loss = F.mse_loss(current_q1, target_q_value)
                    critic2_loss = F.mse_loss(current_q2, target_q_value)
                    critic_loss = critic1_loss + critic2_loss
                    
                    self.critic_optimizer.zero_grad()
                    if self.clip_grad:
                        torch.nn.utils.clip_grad_norm_(self.critic1.parameters(), self.max_grad_norm)
                        torch.nn.utils.clip_grad_norm_(self.critic2.parameters(), self.max_grad_norm)
                    critic_loss.backward()
                    self.critic_optimizer.step()
                    
                    # Train Noise Critics (mapping between noise and action spaces)
                    if self.global_update % self.noise_critic_frequency == 0:
                        with torch.no_grad():
                            # Sample noise from Gaussian for current observations
                            gaussian_noise = torch.randn((data.obs.shape[0], self.dp_pred_horizon, self.act_dim), device=self.device)
                            # Get action chunks from diffusion policy using this noise
                            diffusion_action_chunks = self.dp_policy.get_action(data.obs, initial_noise=gaussian_noise)  # (B, act_horizon, act_dim)
                            diffusion_action_chunks_flat = diffusion_action_chunks.flatten(start_dim=1)  # Flatten for critic
                            # Get critic values for these actions
                            if self.noise_critic_target == "critic":
                                target_critic1_value = self.critic1(data.obs, diffusion_action_chunks_flat)
                                target_critic2_value = self.critic2(data.obs, diffusion_action_chunks_flat)
                            elif self.noise_critic_target == "critic_target":
                                target_critic1_value = self.critic1_target(data.obs, diffusion_action_chunks_flat)
                                target_critic2_value = self.critic2_target(data.obs, diffusion_action_chunks_flat)
                            else:
                                raise ValueError(f"Invalid noise critic target: {self.noise_critic_target}")
                        
                        # Predict noise critic values
                        noise_critic1_pred = self.noise_critic1(data.obs, gaussian_noise)
                        noise_critic2_pred = self.noise_critic2(data.obs, gaussian_noise)
                        
                        # Loss: MSE between noise critic predictions and actual critic values
                        noise_critic1_loss = F.mse_loss(noise_critic1_pred, target_critic1_value)
                        noise_critic2_loss = F.mse_loss(noise_critic2_pred, target_critic2_value)
                        noise_critic_loss = noise_critic1_loss + noise_critic2_loss
                        
                        self.noise_critic_optimizer.zero_grad()
                        noise_critic_loss.backward()
                        if self.clip_grad:
                            torch.nn.utils.clip_grad_norm_(self.noise_critic1.parameters(), self.max_grad_norm)
                            torch.nn.utils.clip_grad_norm_(self.noise_critic2.parameters(), self.max_grad_norm)
                        self.noise_critic_optimizer.step()
                    
                    # Train Noise Actor (SAC-style using Noise Critics)
                    if self.global_update % self.policy_frequency == 0:
                        # Sample noise from actor
                        sampled_noise, log_probs = self.noise_actor.get_action(data.obs)
                        
                        # Get Q values from noise critics
                        q1_noise = self.noise_critic1(data.obs, sampled_noise)
                        q2_noise = self.noise_critic2(data.obs, sampled_noise)
                        min_q_noise = torch.min(q1_noise, q2_noise)
                        
                        # Actor loss: maximize Q value, minimize entropy
                        if self.no_entropy:
                            noise_actor_loss = -min_q_noise.mean()
                        else:
                            noise_actor_loss = (self.alpha * log_probs - min_q_noise).mean()
                        
                        self.noise_actor_optimizer.zero_grad()
                        noise_actor_loss.backward()
                        if self.clip_grad:
                            torch.nn.utils.clip_grad_norm_(self.noise_actor.parameters(), self.max_grad_norm)
                        self.noise_actor_optimizer.step()
                        
                        # Update entropy coefficient
                        if self.autotune and self.log_alpha is not None and self.alpha_optimizer is not None and self.target_entropy is not None and not self.no_entropy:
                            with torch.no_grad():
                                _, log_probs_detached = self.noise_actor.get_action(data.obs)
                            alpha_loss = (-self.log_alpha.exp() * (log_probs_detached + self.target_entropy)).mean()
                            
                            self.alpha_optimizer.zero_grad()
                            alpha_loss.backward()
                            if self.clip_grad:
                                torch.nn.utils.clip_grad_norm_([self.log_alpha], self.max_grad_norm)
                            self.alpha_optimizer.step()
                            self.alpha = self.log_alpha.exp().item()
                            mean_log_probs = log_probs_detached.mean().item()
                    
                    # Update target networks
                    if self.global_update % self.target_network_frequency == 0:
                        self._update_target_networks(self.tau)
                
                # Logging
                self._log("losses/critic1_loss", critic1_loss.item(), self.total_steps)
                self._log("losses/critic2_loss", critic2_loss.item(), self.total_steps)
                self._log("losses/critic_loss", critic_loss.item() / 2.0, self.total_steps)
                self._log("losses/noise_critic1_loss", noise_critic1_loss.item(), self.total_steps)
                self._log("losses/noise_critic2_loss", noise_critic2_loss.item(), self.total_steps)
                self._log("losses/noise_critic_loss", noise_critic_loss.item() / 2.0, self.total_steps)
                self._log("losses/noise_actor_loss", noise_actor_loss.item(), self.total_steps)
                self._log("losses/alpha", self.alpha, self.total_steps)
                self._log("losses/mean_log_probs", mean_log_probs, self.total_steps)
                if self.autotune and alpha_loss is not None:
                    self._log("losses/alpha_loss", alpha_loss.item(), self.total_steps)
                
                # Save checkpoint
                if self.checkpoint_prefix is not None and (old_total_steps // self.checkpoint_freq) < (self.total_steps // self.checkpoint_freq):
                    save_step = (self.total_steps // self.checkpoint_freq) * self.checkpoint_freq
                    self.save(f"{self.checkpoint_prefix}_{save_step}.pt")
                
                pbar.update(self.num_envs * self.training_freq)
                pbar.set_postfix({"Steps": self.total_steps, "Alpha": f"{self.alpha:.4f}"})
        
        # Save final checkpoint
        if self.checkpoint_prefix is not None:
            self.save(f"{self.checkpoint_prefix}_final.pt")
        
        print("Learning finished")

    def save(self, model_path: str):
        """Save the DSRL model."""
        if self.dp_policy is None:
            raise ValueError("Cannot save model: dp_policy is not loaded. Please load dp_policy before saving.")
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(
            {
                "dp_policy_state_dict": self.dp_policy.state_dict(),
                "noise_actor_state_dict": self.noise_actor.state_dict(),
                "noise_critic1_state_dict": self.noise_critic1.state_dict(),
                "noise_critic2_state_dict": self.noise_critic2.state_dict(),
                "critic1_state_dict": self.critic1.state_dict(),
                "critic2_state_dict": self.critic2.state_dict(),
                "critic1_target_state_dict": self.critic1_target.state_dict(),
                "critic2_target_state_dict": self.critic2_target.state_dict(),
                "noise_actor_optimizer_state_dict": self.noise_actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
                "noise_critic_optimizer_state_dict": self.noise_critic_optimizer.state_dict(),
                "log_alpha": self.log_alpha if self.autotune else None,
                "alpha": self.alpha,
                "total_steps": self.total_steps,
                "kwargs": self.kwargs,
            },
            model_path,
        )
        print(f"Saved model to {model_path}")

    def _log(self, tag: str, value: float, step: int):
        if self.use_wandb:
            self.wandb.log({tag: value, "global_step": step})
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    @classmethod
    def load(cls, model_path: str, vec_env: VectorEnv = None, device: Optional[str] = None, dp_checkpoint_path: Optional[str] = None):
        """
        Load the DSRL model.
        
        Args:
            model_path: Path to the DSRL checkpoint
            vec_env: Vector environment (optional)
            device: Device to load on (optional)
            dp_checkpoint_path: Optional path to diffusion policy checkpoint.
                               If None and checkpoint has dp_policy_state_dict, will try to load from checkpoint.
                               If None and checkpoint doesn't have dp_policy_state_dict, will use dp_checkpoint_path from kwargs.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        checkpoint = torch.load(model_path, map_location=device)
        kwargs = checkpoint.get("kwargs", {})
        
        # Use provided dp_checkpoint_path or fall back to kwargs
        if dp_checkpoint_path is None:
            dp_checkpoint_path = kwargs.get("dp_checkpoint_path")
        
        # Update kwargs with provided dp_checkpoint_path if given
        if dp_checkpoint_path is not None:
            kwargs["dp_checkpoint_path"] = dp_checkpoint_path
        
        model = cls(vec_env=vec_env, device=device, **kwargs)
        
        # Load dp_policy weights if available in checkpoint
        if os.path.exists(model.dp_checkpoint_path):
            model._load_dp_policy(dp_checkpoint_path=model.dp_checkpoint_path)
        elif "dp_policy_state_dict" in checkpoint:
            model._load_dp_policy(dp_checkpoint_path=None, checkpoint=checkpoint)
        else:
            raise ValueError("dp_policy_state_dict not found in checkpoint and dp_checkpoint_path does not exist")
        
        model.noise_actor.load_state_dict(checkpoint["noise_actor_state_dict"])
        model.noise_critic1.load_state_dict(checkpoint["noise_critic1_state_dict"])
        model.noise_critic2.load_state_dict(checkpoint["noise_critic2_state_dict"])
        model.critic1.load_state_dict(checkpoint["critic1_state_dict"])
        model.critic2.load_state_dict(checkpoint["critic2_state_dict"])
        model.critic1_target.load_state_dict(checkpoint["critic1_target_state_dict"])
        model.critic2_target.load_state_dict(checkpoint["critic2_target_state_dict"])
        model.noise_actor_optimizer.load_state_dict(checkpoint["noise_actor_optimizer_state_dict"])
        model.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
        model.noise_critic_optimizer.load_state_dict(checkpoint["noise_critic_optimizer_state_dict"])
        
        if model.autotune and checkpoint.get("log_alpha") is not None:
            model.log_alpha.data.copy_(checkpoint["log_alpha"])
            model.alpha = model.log_alpha.exp().item()
        
        model.total_steps = checkpoint.get("total_steps", 0)
        
        print(f"Loaded model from {model_path}")
        return model

    def predict(self, raw_obs: Any, deterministic: bool = True) -> np.ndarray:
        """
        Predict action from raw observation. Returns raw actions for inference/evaluation.
        Used during evaluation (query_callback) where RCCarWrapper expects raw actions.
        
        Note: During training, learn() uses normalized actions for RCCarEnvTrainWrapper.
        This predict() method is for inference only and returns raw actions.
        
        Args:
            raw_obs: Raw observation, shape (obs_dim,) or (1, obs_dim)
            deterministic: Whether to use deterministic (mean) or stochastic policy
        
        Returns:
            action: Raw action, shape (1, act_dim) with:
                steer: [-max_steer, max_steer]
                speed: [min_speed, max_speed]
        """
        if self.dp_policy is None:
            raise ValueError("dp_policy is not loaded. Please load dp_policy before using this method.")
        
        obs_arr = np.asarray(raw_obs)
        if obs_arr.ndim == 1:
            obs_arr = obs_arr.reshape(1, -1)
        
        # Get normalized action from _select_action
        action_norm = self._select_action(obs_arr, deterministic=deterministic)
        
        # Denormalize to raw action space for inference
        if action_norm.ndim == 1:
            action_norm = action_norm.reshape(1, -1)
        
        action_raw = self.dp_policy.denormalize_action(action_norm)
        
        if action_raw.ndim == 1:
            return action_raw.reshape(1, -1)
        return action_raw