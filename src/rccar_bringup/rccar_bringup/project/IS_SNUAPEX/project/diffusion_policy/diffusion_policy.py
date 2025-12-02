import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from collections import defaultdict, deque

from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from .conditional_unet1d import ConditionalUnet1D
from dataclasses import dataclass, field
from typing import Optional, List

class DiffusionPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        obs_horizon: int = 2,
        pred_horizon: int = 8,
        output_horizon: int = 4,
        diffusion_step_embed_dim: int = 128,
        unet_dims: List[int] = [256, 512, 1024],
        n_groups: int = 8,
        num_diffusion_iters: int = 10,
        max_obs_value: float = 4.0,
        obs_downsample: int = 9,
        raw_obs_dim: int = 720,
        max_steer: float = 0.5,
        min_speed: float = 0.5,
        max_speed: float = 2.0,
    ):
        """
        Diffusion Policy for robotics control with observation history but no action chunking.
        
        Note: Internally uses pred_horizon=8 for U-Net compatibility, but only outputs
        the first action (no action chunking).
        
        Args:
            obs_dim: Dimension of a single observation (after downsampling)
            act_dim: Dimension of action space (should be normalized to [-1, 1])
            obs_horizon: Number of past observations to condition on
            diffusion_step_embed_dim: Embedding dimension for diffusion timesteps
            unet_dims: List of dimensions for U-Net downsampling blocks
            n_groups: Number of groups for GroupNorm layers
            num_diffusion_iters: Number of denoising iterations
            max_obs_value: Maximum value for clipping observations
            obs_downsample: Downsample raw observations to this dimension
            raw_obs_dim: Original observation dimension before downsampling
            max_steer: Maximum steering angle for denormalization
            min_speed: Minimum speed for denormalization
            max_speed: Maximum speed for denormalization
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs_horizon = obs_horizon
        self.act_horizon = 1  # No action chunking - predict and execute one action at a time
        # U-Net needs minimum sequence length for downsampling operations
        # We predict longer sequence but only use the first action
        self.pred_horizon = pred_horizon  # Internal prediction horizon for U-Net
        self.output_horizon = output_horizon  # Only output/use one action
        
        # Preprocessing parameters
        self.max_obs_value = max_obs_value
        self.obs_downsample = obs_downsample
        self.raw_obs_dim = raw_obs_dim
        
        # Action normalization parameters (for denormalization)
        self.max_steer = max_steer
        self.min_speed = min_speed
        self.max_speed = max_speed

        self.noise_pred_net = ConditionalUnet1D(
            input_dim=self.act_dim,
            global_cond_dim=obs_horizon * obs_dim,  # Flattened observation history
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=unet_dims,
            n_groups=n_groups,
        )
        self.num_diffusion_iters = num_diffusion_iters
        self.noise_scheduler = DDIMScheduler(
            num_train_timesteps=self.num_diffusion_iters,
            beta_schedule='squaredcos_cap_v2',  # has big impact on performance, try not to change
            clip_sample=True,  # clip output to [-1,1] to improve stability
            prediction_type='epsilon'  # predict noise (instead of denoised action)
        )
        
        # Per-environment observation history buffers for inference
        # Dictionary mapping environment index to (obs_buffer, action_buffer) tuple
        self.env_buffers = {}  # {env_idx: (obs_buffer: deque, action_buffer: deque), ...}
        self.device = None  # Will be set when model is moved to device
        
    def _get_or_create_buffers(self, env_idx: int):
        """
        Get or create buffers for a specific environment index.
        
        Args:
            env_idx: Environment index
        
        Returns:
            tuple: (obs_buffer, action_buffer) for the environment
        """
        if env_idx not in self.env_buffers:
            obs_buffer = deque(maxlen=self.obs_horizon)
            action_buffer = deque(maxlen=self.output_horizon)
            self.env_buffers[env_idx] = (obs_buffer, action_buffer)
        return self.env_buffers[env_idx]

    def compute_loss(self, obs_seq, action_seq):
        """
        Compute the diffusion loss for training.
        
        Args:
            obs_seq: Observation history of shape (B, obs_horizon, obs_dim)
            action_seq: Target action of shape (B, pred_horizon, act_dim)
        
        Returns:
            MSE loss between predicted and actual noise
        """
        B = obs_seq.shape[0]
        device = obs_seq.device

        # observation as FiLM conditioning
        obs_cond = obs_seq.flatten(start_dim=1)  # (B, obs_horizon * obs_dim)

        # Repeat action to match pred_horizon
        # We only have one action, but U-Net needs longer sequence
        # sample noise to add to actions
        noise = torch.randn((B, self.pred_horizon, self.act_dim), device=device)

        # sample a diffusion iteration for each data point
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=device
        ).long()

        # add noise to the clean actions according to the noise magnitude at each diffusion iteration
        # (this is the forward diffusion process)
        noisy_action_seq = self.noise_scheduler.add_noise(
            action_seq, noise, timesteps)

        # predict the noise residual
        noise_pred = self.noise_pred_net(
            noisy_action_seq, timesteps, global_cond=obs_cond)

        # Compute loss on all timesteps (same action repeated, so all contribute equally)
        return F.mse_loss(noise_pred, noise)

    def get_action(self, obs_seq, initial_noise=None):
        """
        Generate action from observation history using iterative denoising.
        
        Args:
            obs_seq: Observation history of shape (B, obs_horizon, obs_dim)
            initial_noise: Optional initial noise of shape (B, pred_horizon, act_dim).
                          If None, samples from Gaussian noise.
        
        Returns:
            action: Predicted action of shape (B, output_horizon, act_dim)
        """
        # obs_seq: (B, obs_horizon, obs_dim)
        B = obs_seq.shape[0]
        with torch.no_grad():
            # Set timesteps for DDIM scheduler (required for inference)
            self.noise_scheduler.set_timesteps(self.num_diffusion_iters)
            
            obs_cond = obs_seq.flatten(start_dim=1)  # (B, obs_horizon * obs_dim)

            # Initialize action sequence from provided noise or Gaussian noise
            if initial_noise is not None:
                noisy_action_seq = initial_noise.clone()
            else:
                noisy_action_seq = torch.randn((B, self.pred_horizon, self.act_dim), device=obs_seq.device) * self.noise_action_scale

            for k in self.noise_scheduler.timesteps:
                # predict noise
                noise_pred = self.noise_pred_net(
                    sample=noisy_action_seq,
                    timestep=k,
                    global_cond=obs_cond,
                )

                # inverse diffusion step (remove noise)
                noisy_action_seq = self.noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=k,
                    sample=noisy_action_seq,
                ).prev_sample

        # Return output_horizon actions
        return noisy_action_seq[:, :self.output_horizon]  # (B, output_horizon, act_dim)
    
    def preprocess_obs(self, obs):
        """
        Preprocess observation: downsample and clip.
        
        Args:
            obs: Raw observation array (can be any shape, will be flattened)
        
        Returns:
            Preprocessed observation (obs_downsample,)
        """
        # Do not flatten the input. Accept either a single observation (D,) or a batch (N, D).
        arr = np.array(obs)

        # Sanitize values elementwise
        arr = np.nan_to_num(arr, nan=0.0, posinf=self.max_obs_value, neginf=0.0)
        arr = np.clip(arr, 0.0, self.max_obs_value)

        # Downsample indices (from raw_obs_dim to obs_downsample)
        idx = np.linspace(0, self.raw_obs_dim - 1, self.obs_downsample).round().astype(int)

        # Batch of observations (N, D)
        if arr.shape[1] == self.raw_obs_dim:
            arr = arr[:, idx]
        return arr.astype(np.float32)
    
    def denormalize_action(self, action_normalized):
        """
        Denormalize actions from [-1, 1] to raw action space.
        
        Args:
            action_normalized: Normalized action in [-1, 1], shape (B, act_dim) or (act_dim,)
        
        Returns:
            action_raw: Denormalized action in raw space, same shape as input
        """
        action_normalized = np.asarray(action_normalized)
        is_1d = action_normalized.ndim == 1
        if is_1d:
            action_normalized = action_normalized.reshape(1, -1)
        
        # Denormalize: Steer: [-1, 1] -> [-max_steer, max_steer]
        steer_raw = action_normalized[:, 0] * self.max_steer
        
        # Denormalize: Speed: [-1, 1] -> [min_speed, max_speed]
        speed_normalized = action_normalized[:, 1]
        speed_raw = (speed_normalized + 1.0) / 2.0 * (self.max_speed - self.min_speed) + self.min_speed
        
        action_raw = np.stack([steer_raw, speed_raw], axis=1)
        
        if is_1d:
            action_raw = action_raw[0]
        
        return action_raw

    def normalize_action(self, action_raw):
        """
        Normalize actions from raw action space to [-1, 1].
        
        Args:
            action_raw: Raw action, shape (..., 2) with [steer, speed]
                steer: [-max_steer, max_steer]
                speed: [min_speed, max_speed]
        
        Returns:
            action_normalized: Normalized actions in [-1, 1] range
        """
        action_raw = np.asarray(action_raw)
        original_shape = action_raw.shape
        action_raw = action_raw.reshape(-1, 2)
        
        # Denormalize: Steer: [-1, 1] -> [-max_steer, max_steer]
        steer_normalized = action_raw[:, 0] / self.max_steer
        
        # Denormalize: Speed: [-1, 1] -> [min_speed, max_speed]
        speed_normalized = 2.0 * (action_raw[:, 1] - self.min_speed) / (self.max_speed - self.min_speed) - 1.0
        
        action_normalized = np.stack([steer_normalized, speed_normalized], axis=1)
        return action_normalized.reshape(original_shape)
    
    def predict(self, obs, deterministic=True, env_indices=None):
        """
        Predict action from raw observation (compatible with PPO interface).
        Automatically manages per-environment observation history buffers and preprocessing.
        
        Args:
            obs: Raw observation, can be:
                - Single: (raw_obs_dim,) -> uses env_idx=0
                - Batched: (num_envs, raw_obs_dim) -> uses env_indices 0 to num_envs-1
            deterministic: Ignored (diffusion is deterministic after training)
            env_indices: Optional list of environment indices. If None, inferred from obs shape.
                For single obs, uses [0]. For batched obs, uses [0, 1, ..., num_envs-1].
        
        Returns:
            action: Predicted action as numpy array:
                - Single obs: shape (1, act_dim)
                - Batched obs: shape (num_envs, act_dim)
        """
        obs = np.asarray(obs)
        is_single = obs.ndim == 1
        if is_single:
            obs = obs.reshape(1, -1)  # (1, raw_obs_dim)
        
        num_envs = obs.shape[0]
        
        # Determine environment indices
        if env_indices is None:
            env_indices = list(range(num_envs))
        else:
            if len(env_indices) != num_envs:
                raise ValueError(f"Number of env_indices ({len(env_indices)}) must match obs batch size ({num_envs})")
        
        # Preprocess all observations in parallel
        obs_processed_all = self.preprocess_obs(obs)  # (num_envs, obs_downsample)
        
        # Get or create buffers for all environments
        buffers = [self._get_or_create_buffers(env_idx) for env_idx in env_indices]
        
        # Update observation buffers and identify which envs need new action chunks
        need_new_chunks = []
        need_new_chunk_indices = []
        
        for i, (env_idx, (obs_buffer, action_buffer)) in enumerate(zip(env_indices, buffers)):
            obs_processed = obs_processed_all[i]  # (obs_downsample,)
            
            # Update observation buffer with new observation
            obs_buffer.append(obs_processed)
            
            # Check if we need to generate new action chunk
            if len(action_buffer) == 0:
                # Fill buffer if not full yet (repeat first observation for history)
                while len(obs_buffer) < self.obs_horizon:
                    obs_buffer.appendleft(obs_processed)
                
                # Collect observation sequence for batch processing
                obs_seq = np.array(list(obs_buffer))  # (obs_horizon, obs_dim)
                need_new_chunks.append(obs_seq)
                need_new_chunk_indices.append(i)
        
        # Batch generate action chunks for environments that need them
        if len(need_new_chunks) > 0:
            # Stack observation sequences: (num_needed, obs_horizon, obs_dim)
            obs_seq_batch = np.stack(need_new_chunks, axis=0)
            
            # Convert to tensor
            obs_seq_tensor = torch.from_numpy(obs_seq_batch).float()  # (num_needed, obs_horizon, obs_dim)
            
            # Set device if not set
            if self.device is None:
                self.device = next(self.parameters()).device
            
            obs_seq_tensor = obs_seq_tensor.to(self.device)
            
            # Batch generate actions using diffusion (outputs normalized actions)
            with torch.no_grad():
                action_chunks = self.get_action(obs_seq_tensor).cpu().numpy()  # (num_needed, output_horizon, act_dim) normalized
                action_chunks = np.transpose(action_chunks, (1, 0, 2))  # (output_horizon, num_needed, act_dim)
            
            # Distribute action chunks to respective buffers
            # Each buffer element should be (1, act_dim) to match original format
            for idx_in_batch, env_idx_in_original in enumerate(need_new_chunk_indices):
                _, action_buffer = buffers[env_idx_in_original]
                action_chunk = action_chunks[:, idx_in_batch, :]  # (output_horizon, act_dim)
                # Convert to list of (1, act_dim) arrays for extend()
                for t in range(action_chunk.shape[0]):
                    action_buffer.append(action_chunk[t:t+1])  # (1, act_dim)
        
        # Pop actions from all buffers in parallel
        actions_normalized = []
        for obs_buffer, action_buffer in buffers:
            action_normalized = action_buffer.popleft()  # (1, act_dim) from buffer
            # Extract action vector (1, act_dim) -> (act_dim,)
            actions_normalized.append(action_normalized[0] if action_normalized.ndim > 1 else action_normalized)
        
        # Stack and denormalize all actions in parallel
        actions_normalized_arr = np.stack(actions_normalized, axis=0)  # (num_envs, act_dim)
        actions_raw = self.denormalize_action(actions_normalized_arr)  # (num_envs, act_dim)
        
        # Return single action if input was single
        if is_single:
            return actions_raw.reshape(1, -1)  # (1, act_dim)
        return actions_raw  # (num_envs, act_dim)
    
    def reset_buffer(self, env_indices=None):
        """
        Reset observation history buffers for specified environments.
        
        Args:
            env_indices: Optional list of environment indices to reset. If None, resets all buffers.
                If empty list, does nothing.
        """
        if env_indices is None:
            # Reset all buffers
            self.env_buffers.clear()
        else:
            # Reset only specified environments
            for env_idx in env_indices:
                if env_idx in self.env_buffers:
                    obs_buffer, action_buffer = self.env_buffers[env_idx]
                    obs_buffer.clear()
                    action_buffer.clear()
    
    def to(self, device):
        """Override to() to track device."""
        self.device = device
        return super().to(device)
    
    @classmethod
    def load(cls, model_path=None, checkpoint=None, device=None):
        """
        Load a trained diffusion policy from checkpoint.
        
        Args:
            model_path: Path to the saved model checkpoint
            device: Device to load model on ('cuda', 'cpu', etc.)
        
        Returns:
            Loaded DiffusionPolicy instance
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load checkpoint
        if model_path is not None:
            checkpoint = torch.load(model_path, map_location=device)
        else:
            checkpoint = checkpoint
        
        # Get model parameters from saved args
        if 'args' in checkpoint:
            saved_args = checkpoint['args']
            obs_dim = getattr(saved_args, 'obs_downsample', 9)
            obs_horizon = getattr(saved_args, 'obs_horizon', 2)
            pred_horizon = getattr(saved_args, 'pred_horizon', 8)
            output_horizon = getattr(saved_args, 'output_horizon', 4)
            num_diffusion_iters = getattr(saved_args, 'num_diffusion_iters', 10)
            max_obs_value = getattr(saved_args, 'max_obs_value', 4.0)
            obs_downsample = getattr(saved_args, 'obs_downsample', 9)
            raw_obs_dim = 720  # Standard lidar dimension
            max_steer = getattr(saved_args, 'max_steer', 0.5)
            min_speed = getattr(saved_args, 'min_speed', 0.5)
            max_speed = getattr(saved_args, 'max_speed', 2.0)
        else:
            # Fallback defaults
            obs_dim = 9
            obs_horizon = 2
            pred_horizon = 8
            output_horizon = 4
            num_diffusion_iters = 10
            max_obs_value = 4.0
            obs_downsample = 9
            raw_obs_dim = 720
            max_steer = 0.5
            min_speed = 0.5
            max_speed = 2.0
        
        # Create policy instance
        policy = cls(
            obs_dim=obs_dim,
            act_dim=2,  # steer, speed
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            output_horizon=output_horizon,
            diffusion_step_embed_dim=128,
            unet_dims=[256, 512, 1024],
            n_groups=8,
            num_diffusion_iters=num_diffusion_iters,
            max_obs_value=max_obs_value,
            obs_downsample=obs_downsample,
            raw_obs_dim=raw_obs_dim,
            max_steer=max_steer,
            min_speed=min_speed,
            max_speed=max_speed
        )
        
        # Load weights
        policy.load_state_dict(checkpoint['policy_state_dict'])
        policy.to(device)
        policy.eval()
        
        # print(f"Loaded DiffusionPolicy from {model_path}")
        # print(f"  - obs_dim: {obs_dim}, obs_horizon: {obs_horizon}")
        # print(f"  - pred_horizon: {pred_horizon}, output_horizon: {output_horizon}")
        # print(f"  - num_diffusion_iters: {num_diffusion_iters}")
        # print(f"  - max_obs_value: {max_obs_value}, downsample: {obs_downsample}")
        # print(f"  - action ranges: steer=[-{max_steer}, {max_steer}], speed=[{min_speed}, {max_speed}]")
        
        return policy