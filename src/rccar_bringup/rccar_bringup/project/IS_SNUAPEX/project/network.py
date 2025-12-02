from typing import Tuple

import numpy as np

import torch
import torch.nn as nn


"""
TODO: This skeleton code serves as a guideline;
feel free to modify or replace any part of it.
"""


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        """
        TODO: Freely define model layers
        """

        # 공통 특징 추출기 (Feature Extractor)
        # 720차원(Lidar) -> 256 -> 128
        self.feature_extractor = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh()
        )

        # Critic Network (가치 판단)
        # 상태의 가치(V)를 1개의 값으로 출력
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # Actor Network (행동 결정 - Mean)
        # 행동(조향, 속도)의 평균값 출력
        self.actor_mean = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
            nn.Tanh()
        )

        # Actor Log Std (행동 결정 - Std)
        # 탐험(Exploration)을 위한 표준편차 (학습 가능한 파라미터)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        TODO: Freely define model outputs
        """
        features = self.feature_extractor(obs)

        mu = self.actor_mean(features)
        value = self.critic(features)
        logstd = self.actor_logstd.expand_as(mu)

        return mu, value, logstd


class ResActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        """
        TODO: Freely define model layers
        """

        # 공통 특징 추출기 (Feature Extractor)
        # 720차원(Lidar) -> 256 -> 128
        self.obs_feature_extractor = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh()
        )

        # Action feature extractor
        self.act_feature_extractor = nn.Sequential(
            nn.Linear(act_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh()
        )

        # Critic Network (가치 판단)
        # 상태의 가치(V)를 1개의 값으로 출력
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        # Actor Network (행동 결정 - Mean)
        # 행동(조향, 속도)의 평균값 출력
        self.actor_mean = nn.Sequential(
            nn.Linear(256, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
            nn.Tanh()
        )

        # Actor Log Std (행동 결정 - Std)
        # 탐험(Exploration)을 위한 표준편차 (학습 가능한 파라미터)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        TODO: Freely define model outputs
        """
        obs_features = self.obs_feature_extractor(obs)
        act_features = self.act_feature_extractor(act)
        features = torch.cat((obs_features, act_features), dim=-1)

        mu = self.actor_mean(features)
        value = self.critic(obs_features)
        logstd = self.actor_logstd.expand_as(mu)

        return mu, value, logstd
    
    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        obs_features = self.obs_feature_extractor(obs)
        value = self.critic(obs_features)
        return value

# Constants for log std bounds (same as SAC)
LOG_STD_MAX = 2
LOG_STD_MIN = -5


class NoiseActor(nn.Module):
    """
    Noise Actor for DSRL: generates initial noise for diffusion policy.
    Takes observation sequence and outputs noise for pred_horizon.
    """
    def __init__(self, obs_dim: int, act_dim: int, obs_horizon: int = 2, pred_horizon: int = 8, noise_action_scale: float = 1.5):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.act_dim = act_dim
        
        # Input: observation sequence (obs_horizon * obs_dim)
        # Output: initial noise for diffusion (pred_horizon * act_dim)
        obs_input_dim = obs_horizon * obs_dim
        noise_dim = pred_horizon * act_dim
        
        self.backbone = nn.Sequential(
            nn.Linear(obs_input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        
        self.fc_mean = nn.Linear(256, noise_dim)
        self.fc_logstd = nn.Linear(256, noise_dim)
        
        # Action rescaling for tanh-wrapped distribution
        self.register_buffer("action_scale", torch.ones(noise_dim, dtype=torch.float32) * noise_action_scale)
        self.register_buffer("action_bias", torch.zeros(noise_dim, dtype=torch.float32))
        
        # Initialize with small values to start close to Gaussian noise
        nn.init.xavier_uniform_(self.fc_mean.weight, gain=0.01)
        nn.init.constant_(self.fc_mean.bias, 0)
        nn.init.xavier_uniform_(self.fc_logstd.weight, gain=0.01)
        nn.init.constant_(self.fc_logstd.bias, -1)  # Start with small std
    
    def forward(self, obs_seq: torch.Tensor):
        """
        obs_seq: (B, obs_horizon, obs_dim)
        returns: mean, log_std both (B, pred_horizon * act_dim)
        """
        x = obs_seq.flatten(start_dim=1)  # (B, obs_horizon * obs_dim)
        x = self.backbone(x)
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std
    
    def get_action(self, obs_seq: torch.Tensor):
        """
        Sample noise from the actor with tanh-wrapped distribution
        obs_seq: (B, obs_horizon, obs_dim)
        returns: noise (B, pred_horizon, act_dim), log_prob (B, 1)
        """
        mean, log_std = self(obs_seq)
        std = log_std.exp()
        
        # Sample from normal distribution
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # for reparameterization trick
        y_t = torch.tanh(x_t)
        
        # Apply action scaling and bias
        noise_flat = y_t * self.action_scale + self.action_bias
        
        # Calculate log probability with tanh correction
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        
        # Reshape to (B, pred_horizon, act_dim)
        noise = noise_flat.view(-1, self.pred_horizon, self.act_dim)
        
        return noise, log_prob
    
    def get_eval_action(self, obs_seq: torch.Tensor):
        """
        Get deterministic noise (mean) for evaluation with tanh transformation
        obs_seq: (B, obs_horizon, obs_dim)
        returns: noise (B, pred_horizon, act_dim)
        """
        mean, _ = self(obs_seq)
        # Apply tanh transformation and scaling for deterministic evaluation
        noise_flat = torch.tanh(mean) * self.action_scale + self.action_bias
        noise = noise_flat.view(-1, self.pred_horizon, self.act_dim)
        return noise


class NoiseCritic(nn.Module):
    """
    Noise Critic for DSRL: evaluates noise in noise space.
    Maps from (obs_seq, noise) to Q-value.
    """
    def __init__(self, obs_dim: int, act_dim: int, obs_horizon: int = 2, pred_horizon: int = 8):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.act_dim = act_dim
        
        # Input: observation sequence (obs_horizon * obs_dim) + noise (pred_horizon * act_dim)
        obs_input_dim = obs_horizon * obs_dim
        noise_dim = pred_horizon * act_dim
        
        self.net = nn.Sequential(
            nn.Linear(obs_input_dim + noise_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
    
    def forward(self, obs_seq: torch.Tensor, noise: torch.Tensor):
        """
        obs_seq: (B, obs_horizon, obs_dim)
        noise: (B, pred_horizon, act_dim)
        returns: Q-value (B, 1)
        """
        obs_flat = obs_seq.flatten(start_dim=1)  # (B, obs_horizon * obs_dim)
        noise_flat = noise.flatten(start_dim=1)  # (B, pred_horizon * act_dim)
        x = torch.cat([obs_flat, noise_flat], dim=1)
        return self.net(x)


class Critic(nn.Module):
    """
    Critic for DSRL: evaluates action chunks in action space.
    Maps from (obs_seq, action_chunk) to Q-value.
    """
    def __init__(self, obs_dim: int, act_dim: int, obs_horizon: int = 2, act_horizon: int = 4):
        super().__init__()
        self.obs_horizon = obs_horizon
        self.act_dim = act_dim
        self.act_horizon = act_horizon
        
        # Input: observation sequence (obs_horizon * obs_dim) + flattened action chunk (act_horizon * act_dim)
        obs_input_dim = obs_horizon * obs_dim
        action_chunk_dim = act_horizon * act_dim
        
        self.net = nn.Sequential(
            nn.Linear(obs_input_dim + action_chunk_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
    
    def forward(self, obs_seq: torch.Tensor, action_chunk: torch.Tensor):
        """
        obs_seq: (B, obs_horizon, obs_dim)
        action_chunk: (B, act_horizon * act_dim) - flattened action chunk
        returns: Q-value (B, 1)
        """
        obs_flat = obs_seq.flatten(start_dim=1)  # (B, obs_horizon * obs_dim)
        x = torch.cat([obs_flat, action_chunk], dim=1)
        return self.net(x)
