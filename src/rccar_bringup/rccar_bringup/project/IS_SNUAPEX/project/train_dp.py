import os
import time
import argparse
import pickle
from datetime import datetime
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from ruamel.yaml import YAML
from easydict import EasyDict
from ament_index_python.packages import get_package_prefix

from gymnasium.wrappers import RecordEpisodeStatistics

from rccar_gym.env_wrapper import RCCarWrapper
from wrapper import RCCarEnvTrainWrapper
from diffusion_policy.diffusion_policy import DiffusionPolicy


TEAM_NAME = "SNUAPEX"


def get_args():
    parser = argparse.ArgumentParser(description="Train Diffusion Policy for RC Car")
    
    # Environment & Config
    parser.add_argument('--seed', default=42, type=int, help="Random seed")
    parser.add_argument("--env_config", default="configs/env.yaml", type=str)
    parser.add_argument("--dynamic_config", default="configs/dynamic.yaml", type=str)
    parser.add_argument("--num_obstacles", default=10, type=int, help="Number of obstacles")
    
    # Training
    parser.add_argument("--obs_horizon", default=2, type=int, help="Observation history length")
    parser.add_argument("--pred_horizon", default=8, type=int, help="Prediction horizon")
    parser.add_argument("--output_horizon", default=4, type=int, help="Output horizon")
    parser.add_argument("--num_diffusion_iters", default=10, type=int, help="Number of diffusion denoising steps")
    parser.add_argument("--batch_size", default=256, type=int, help="Training batch size")
    parser.add_argument("--learning_rate", default=1e-4, type=float, help="Learning rate")
    parser.add_argument("--num_epochs", default=500, type=int, help="Number of training epochs")
    parser.add_argument("--eval_freq", default=10, type=int, help="Evaluate every N epochs")
    parser.add_argument("--eval_episodes", default=5, type=int, help="Number of evaluation episodes")
    
    # Data
    parser.add_argument("--traj_dir", default="trajectory", type=str)
    parser.add_argument("--model_dir", default="model", type=str)
    parser.add_argument("--model_name", default="diffusion_policy.pt", type=str)
    parser.add_argument("--max_obs_value", default=4.0, type=float, help="Clip lidar observations to this max value")
    parser.add_argument("--obs_downsample", default=9, type=int, help="Downsample 720 lidar rays to this number")
    
    # Logging
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    
    args = parser.parse_args()
    args = EasyDict(vars(args))
    
    # Setup paths
    ws_path = os.path.join(get_package_prefix('rccar_bringup'), "../..")
    
    # Map files
    args.maps = os.path.join(ws_path, 'maps')
    args.maps = [map for map in os.listdir(args.maps) if os.path.isdir(os.path.join(args.maps, map))]
    
    # Configuration files
    args.env_config = os.path.join(ws_path, args.env_config)
    args.dynamic_config = os.path.join(ws_path, args.dynamic_config)
    
    with open(args.env_config, 'r') as f:
        task_args = EasyDict(YAML().load(f))
    with open(args.dynamic_config, 'r') as f:
        dynamic_args = EasyDict(YAML().load(f))
    
    args.update(task_args)
    args.update(dynamic_args)
    
    # Project paths
    project_path = os.path.join(ws_path, f"src/rccar_bringup/rccar_bringup/project/IS_{TEAM_NAME}/project")
    rccar_bringup_path = os.path.join(ws_path, "src/rccar_bringup/rccar_bringup")
    args.project_path = project_path
    args.traj_dir = os.path.join(rccar_bringup_path, args.traj_dir)
    args.model_dir = os.path.join(project_path, args.model_dir)
    args.model_path = os.path.join(args.model_dir, args.model_name)
    
    return args


class TrajectoryDataset(Dataset):
    """Dataset for loading expert trajectories with observation history and action chunking."""
    
    def __init__(self, obs_list, act_list, obs_horizon=3, pred_horizon=8, max_obs_value=4.0):
        """
        Args:
            obs_list: List of observation arrays from trajectories
            act_list: List of action arrays from trajectories
            obs_horizon: Number of past observations to include
            pred_horizon: Number of future actions to predict (action chunking horizon)
            max_obs_value: Maximum value for clipping observations
        """
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.max_obs_value = max_obs_value
        
        # Concatenate all trajectories
        self.all_obs = np.concatenate(obs_list, axis=0)
        self.all_act = np.concatenate(act_list, axis=0)
        
        # Create valid indices (accounting for obs_horizon and pred_horizon)
        traj_starts = [0]
        for obs in obs_list:
            traj_starts.append(traj_starts[-1] + len(obs))
        
        self.valid_indices = []
        for i in range(len(traj_starts) - 1):
            start = traj_starts[i]
            end = traj_starts[i + 1]
            # Each trajectory contributes indices from [start + obs_horizon - 1, end - pred_horizon)
            # We need: obs_horizon past observations, and pred_horizon future actions
            valid_start = start + obs_horizon - 1
            valid_end = end - pred_horizon  # Need pred_horizon future actions available
            if valid_end > valid_start:
                self.valid_indices.extend(range(valid_start, valid_end))
        
        print(f"Dataset created: {len(self.valid_indices)} valid samples from {len(self.all_obs)} total timesteps")
        print(f"  - obs_horizon: {obs_horizon}, pred_horizon: {pred_horizon}")
    
    def __len__(self):
        return len(self.valid_indices)
    
    def __getitem__(self, idx):
        # Get the actual index in the full data array
        actual_idx = self.valid_indices[idx]
        
        # Get observation history: [t - obs_horizon + 1, ..., t]
        obs_start = actual_idx - self.obs_horizon + 1
        obs_end = actual_idx + 1
        obs_seq = self.all_obs[obs_start:obs_end]  # (obs_horizon, obs_dim)
        
        # Get action sequence: [t, t+1, ..., t+pred_horizon-1]
        act_start = actual_idx
        act_end = actual_idx + self.pred_horizon
        action_seq = self.all_act[act_start:act_end]  # (pred_horizon, act_dim)
        
        # Pad with last action if we don't have enough future actions (shouldn't happen due to valid_indices, but safety check)
        if len(action_seq) < self.pred_horizon:
            last_action = action_seq[-1:] if len(action_seq) > 0 else self.all_act[act_start:act_start+1]
            padding = np.repeat(last_action, self.pred_horizon - len(action_seq), axis=0)
            action_seq = np.concatenate([action_seq, padding], axis=0)
        
        return obs_seq.astype(np.float32), action_seq.astype(np.float32)


def load_trajectories(args, train_maps):
    """Load and preprocess trajectory data, similar to SNUAPEX_project1.py."""
    
    def cleaning_obs(obs, max_obs=1e3):
        """Clean observation data: handle NaN, inf, and clip values."""
        obs = np.nan_to_num(obs, nan=0.0, posinf=max_obs, neginf=0.0)
        obs = np.clip(obs, 0.0, max_obs)
        return obs
    
    def data_downsample(X, n=9):
        """Downsample observation from 720 to n dimensions."""
        D = X.shape[1]  # Should be 720
        idx = np.linspace(0, D-1, n).round().astype(int)
        return cleaning_obs(X[:, idx], max_obs=args.max_obs_value)
    
    def load_pkl(pkl_path):
        """Load a single trajectory pickle file."""
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        obs = np.array(data['obs']).astype(np.float32)
        act = np.array(data['act']).astype(np.float32)
        return data_downsample(obs, n=args.obs_downsample), act
    
    def normalize_action_to_tanh_space(act, max_steer, min_speed, max_speed):
        """
        Normalize actions to [-1, 1] range as expected by diffusion policy.
        Steer: [-max_steer, max_steer] -> [-1, 1]
        Speed: [min_speed, max_speed] -> [-1, 1]
        """
        steer = act[:, 0:1] / max_steer  # [-1, 1]
        speed = 2.0 * (act[:, 1:2] - min_speed) / (max_speed - min_speed) - 1.0  # [-1, 1]
        return np.concatenate([steer, speed], axis=1)
    
    print(f"Loading trajectories from {len(train_maps)} maps...")
    
    obs_list = []
    act_list = []
    
    for map_name in tqdm(train_maps, desc="Loading data"):
        for trial in [1, 2, 3, 4]:  # Try both trial 1 and 2
            pkl_path = os.path.join(args.traj_dir, f"{TEAM_NAME}_{map_name}_trial{trial}.pkl")
            if os.path.exists(pkl_path):
                obs, act = load_pkl(pkl_path)
                
                # Normalize actions to [-1, 1]
                act_normalized = normalize_action_to_tanh_space(
                    act, args.max_steer, args.min_speed, args.max_speed
                )
                
                obs_list.append(obs)
                act_list.append(act_normalized)
                # print(f"  Loaded {map_name} trial{trial}: {len(obs)} steps")
    
    if len(obs_list) == 0:
        raise ValueError(f"No trajectory files found in {args.traj_dir}")
    
    return obs_list, act_list


def make_eval_env(args, eval_maps):
    """Create evaluation environment."""
    def make_env_fn():
        base_env = RCCarWrapper(args=args, maps=eval_maps, render_mode=None, seed=args.seed)
        env = RCCarEnvTrainWrapper(
            base_env,
            max_steer=args.max_steer,
            min_speed=args.min_speed,
            max_speed=args.max_speed,
            time_limit=180.0
        )
        return RecordEpisodeStatistics(env)
    
    return make_env_fn()


def evaluate_policy(policy, args, eval_maps, num_episodes=5, device='cuda'):
    """Evaluate the policy on eval maps."""
    policy.eval()
    
    env = make_eval_env(args, eval_maps)
    
    episode_returns = []
    episode_lengths = []
    success_count = 0
    
    for ep in range(num_episodes):
        obs, info = env.reset()
        
        # Reset policy's observation buffer at start of episode
        policy.reset_buffer()
        
        episode_reward = 0
        done = False
        steps = 0
        
        while not done and steps < 10000:
            # Get action from policy (automatically handles preprocessing and obs history)
            action = policy.predict(obs, deterministic=True)  # (1, act_dim)
            action = policy.normalize_action(action)
            action = action[0]  # Extract to (act_dim,)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            steps += 1
        
        episode_returns.append(episode_reward)
        episode_lengths.append(steps)
        
        # Check success (reached waypoint 20)
        if info.get('waypoint', 0) >= 20:
            success_count += 1
    
    env.close()
    policy.train()
    
    return {
        'mean_return': np.mean(episode_returns),
        'std_return': np.std(episode_returns),
        'mean_length': np.mean(episode_lengths),
        'success_rate': success_count / num_episodes
    }


def preprocess_obs(obs, args):
    """Preprocess observation: downsample and clip."""
    obs = np.array(obs).ravel()
    obs = np.nan_to_num(obs, nan=0.0, posinf=args.max_obs_value, neginf=0.0)
    obs = np.clip(obs, 0.0, args.max_obs_value)
    
    # Downsample from 720 to obs_downsample
    if len(obs) == 720:
        idx = np.linspace(0, 719, args.obs_downsample).round().astype(int)
        obs = obs[idx]
    
    return obs.astype(np.float32)


def train():
    args = get_args()
    
    # Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Setup timestamp for logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Create directories
    args.model_dir = os.path.join(args.model_dir, timestamp)
    os.makedirs(args.model_dir, exist_ok=True)
    
    # Setup wandb
    if args.wandb:
        import wandb
        
        wandb.init(
            project=f"IS25_{TEAM_NAME}",
            config=vars(args),
            name=f"dp_{timestamp}",
        )
        print("Weights & Biases logging enabled")
    
    # Define train and eval maps
    # train_maps = ['map18', 'map20', 'map21', 'map26', 'map28', 'map31',
    #               'map39', 'map54', 'map62', 'map66', 'map68', 'map83',
    #               'map91', 'map93']
    train_maps = [f'map{i}' for i in range(1, 501)]
    eval_maps = ['map18', 'map20', 'map26']  # Subset for faster evaluation
    
    print(f"\n{'='*60}")
    print(f"Training Diffusion Policy")
    print(f"{'='*60}")
    print(f"Train maps: {len(train_maps)}")
    print(f"Eval maps: {len(eval_maps)}")
    print(f"Obs horizon: {args.obs_horizon}")
    print(f"Obs dimension: {args.obs_downsample}")
    print(f"Action dimension: 2 (steer, speed)")
    print(f"Diffusion steps: {args.num_diffusion_iters}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"{'='*60}\n")
    
    # Load trajectory data
    obs_list, act_list = load_trajectories(args, train_maps)
    
    # Create dataset and dataloader
    dataset = TrajectoryDataset(
        obs_list, act_list,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        max_obs_value=args.max_obs_value
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    # Create diffusion policy
    policy = DiffusionPolicy(
        obs_dim=args.obs_downsample,
        act_dim=2,  # steer, speed
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        output_horizon=args.output_horizon,
        diffusion_step_embed_dim=128,
        unet_dims=[256, 512, 1024],
        n_groups=8,
        num_diffusion_iters=args.num_diffusion_iters,
        max_obs_value=args.max_obs_value,
        obs_downsample=args.obs_downsample,
        raw_obs_dim=720,
        max_steer=args.max_steer,
        min_speed=args.min_speed,
        max_speed=args.max_speed
    ).to(device)
    
    print(f"Policy created with {sum(p.numel() for p in policy.parameters())} parameters")
    
    # Optimizer
    optimizer = optim.AdamW(policy.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epochs, eta_min=args.learning_rate / 10
    )
    
    # Training loop
    best_success_rate = 0.0
    global_step = 0
    
    print("\nStarting training...\n")
    
    for epoch in range(args.num_epochs):
        policy.train()
        epoch_losses = []
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.num_epochs}")
        for batch_idx, (obs_seq, action_seq) in enumerate(pbar):
            obs_seq = obs_seq.to(device)  # (B, obs_horizon, obs_dim)
            action_seq = action_seq.to(device)  # (B, pred_horizon, act_dim)
            
            # Compute loss
            loss = policy.compute_loss(obs_seq, action_seq)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Logging
            epoch_losses.append(loss.item())
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
            # Log to wandb
            if args.wandb:
                import wandb
                wandb.log({
                    'train/loss': loss.item(),
                    'train/lr': optimizer.param_groups[0]['lr'],
                    'global_step': global_step
                })
            
            global_step += 1
        
        # Epoch summary
        mean_loss = np.mean(epoch_losses)
        print(f"Epoch {epoch+1} - Mean Loss: {mean_loss:.4f}")
        
        # Log epoch metrics
        if args.wandb:
            import wandb
            wandb.log({
                'epoch/mean_loss': mean_loss,
                'epoch/epoch': epoch + 1
            })
        
        # Learning rate step
        scheduler.step()
        
        # Evaluation
        if (epoch + 1) % args.eval_freq == 0 or epoch == 0:
            print(f"\nEvaluating policy...")
            eval_results = evaluate_policy(
                policy, args, eval_maps,
                num_episodes=args.eval_episodes,
                device=device
            )
            
            print(f"Evaluation Results:")
            print(f"  Mean Return: {eval_results['mean_return']:.2f} ± {eval_results['std_return']:.2f}")
            print(f"  Mean Length: {eval_results['mean_length']:.1f}")
            print(f"  Success Rate: {eval_results['success_rate']:.2%}")
            
            # Log to wandb
            if args.wandb:
                import wandb
                wandb.log({
                    'eval/mean_return': eval_results['mean_return'],
                    'eval/std_return': eval_results['std_return'],
                    'eval/mean_length': eval_results['mean_length'],
                    'eval/success_rate': eval_results['success_rate'],
                    'epoch': epoch + 1
                })
            
            # Save best model
            if eval_results['success_rate'] > best_success_rate:
                best_success_rate = eval_results['success_rate']
                best_model_path = os.path.join(args.model_dir, f"best_{args.model_name}")
                torch.save({
                    'epoch': epoch,
                    'policy_state_dict': policy.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'success_rate': best_success_rate,
                    'args': args,
                }, best_model_path)
                print(f"  Saved best model to {best_model_path}")
                
                # Log best model to wandb
                if args.wandb:
                    import wandb
                    wandb.log({
                        'best/success_rate': best_success_rate,
                        'best/epoch': epoch + 1
                    })
                    # Optionally save model artifact to wandb
                    artifact = wandb.Artifact(f'diffusion_policy_best', type='model')
                    artifact.add_file(best_model_path)
                    wandb.log_artifact(artifact)
        
        # Save checkpoint every 50 epochs
        if (epoch + 1) % 50 == 0:
            checkpoint_path = os.path.join(args.model_dir, f"checkpoint_epoch{epoch+1}.pt")
            torch.save({
                'epoch': epoch,
                'policy_state_dict': policy.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'args': args,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")
    
    # Save final model
    final_model_path = args.model_path
    torch.save({
        'epoch': args.num_epochs,
        'policy_state_dict': policy.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'args': args,
    }, final_model_path)
    print(f"\nTraining complete! Final model saved to {final_model_path}")
    
    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == '__main__':
    train()