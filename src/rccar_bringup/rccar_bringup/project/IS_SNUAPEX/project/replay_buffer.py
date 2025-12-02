from dataclasses import dataclass
import torch


@dataclass
class ReplayBufferSample:
    obs: torch.Tensor
    next_obs: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor


class ReplayBuffer:
    def __init__(self, num_envs: int, buffer_size: int, obs_shape: tuple, action_chunk_dim: int, 
                 storage_device: torch.device, sample_device: torch.device):
        """
        Efficient replay buffer using pre-allocated tensors.
        
        Args:
            num_envs: Number of parallel environments
            buffer_size: Total buffer size
            obs_shape: Shape of observation sequence (obs_horizon, obs_dim)
            action_chunk_dim: Dimension of flattened action chunk (act_horizon * act_dim)
            storage_device: Device to store buffer on ('cpu' or 'cuda')
            sample_device: Device to sample to ('cpu' or 'cuda')
        """
        self.buffer_size = buffer_size
        self.pos = 0
        self.full = False
        self.num_envs = num_envs
        self.storage_device = storage_device
        self.sample_device = sample_device
        self.per_env_buffer_size = buffer_size // num_envs
        
        # Pre-allocate tensors for efficient storage
        self.obs = torch.zeros((self.per_env_buffer_size, self.num_envs) + obs_shape, 
                              dtype=torch.float32).to(storage_device)
        self.next_obs = torch.zeros((self.per_env_buffer_size, self.num_envs) + obs_shape, 
                                   dtype=torch.float32).to(storage_device)
        self.actions = torch.zeros((self.per_env_buffer_size, self.num_envs, action_chunk_dim), 
                                  dtype=torch.float32).to(storage_device)
        self.rewards = torch.zeros((self.per_env_buffer_size, self.num_envs), 
                                  dtype=torch.float32).to(storage_device)
        self.dones = torch.zeros((self.per_env_buffer_size, self.num_envs), 
                                dtype=torch.float32).to(storage_device)

    def add(self, obs: torch.Tensor, next_obs: torch.Tensor, action: torch.Tensor, 
            reward: torch.Tensor, done: torch.Tensor):
        """
        Add transitions to buffer.
        
        Args:
            obs: Observation sequences (num_envs, obs_horizon, obs_dim)
            next_obs: Next observation sequences (num_envs, obs_horizon, obs_dim)
            action: Action chunks (num_envs, act_horizon * act_dim)
            reward: Rewards (num_envs,)
            done: Done flags (num_envs,)
        """
        if self.storage_device == torch.device("cpu"):
            obs = obs.cpu()
            next_obs = next_obs.cpu()
            action = action.cpu()
            reward = reward.cpu()
            done = done.cpu()

        self.obs[self.pos] = obs
        self.next_obs[self.pos] = next_obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done

        self.pos += 1
        if self.pos == self.per_env_buffer_size:
            self.full = True
            self.pos = 0
            
    def sample(self, batch_size: int):
        """
        Sample a batch from the replay buffer.
        
        Args:
            batch_size: Number of samples to return
            
        Returns:
            ReplayBufferSample with tensors on sample_device
        """
        if self.full:
            batch_inds = torch.randint(0, self.per_env_buffer_size, size=(batch_size,), 
                                     device=self.storage_device)
        else:
            batch_inds = torch.randint(0, self.pos, size=(batch_size,), 
                                     device=self.storage_device)
        env_inds = torch.randint(0, self.num_envs, size=(batch_size,), 
                                device=self.storage_device)
        return ReplayBufferSample(
            obs=self.obs[batch_inds, env_inds].to(self.sample_device),
            next_obs=self.next_obs[batch_inds, env_inds].to(self.sample_device),
            actions=self.actions[batch_inds, env_inds].to(self.sample_device),
            rewards=self.rewards[batch_inds, env_inds].to(self.sample_device),
            dones=self.dones[batch_inds, env_inds].to(self.sample_device)
        )
    
    def __len__(self):
        """Return current buffer size."""
        if self.full:
            return self.per_env_buffer_size * self.num_envs
        return self.pos * self.num_envs



