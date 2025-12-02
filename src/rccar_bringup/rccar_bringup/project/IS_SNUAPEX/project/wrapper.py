import numpy as np
import os

import gymnasium as gym
from gymnasium.spaces import Box

# Visualization imports
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("[Warning] Matplotlib not available. Visualization disabled.")


"""
TODO: This skeleton code serves as a guideline;
feel free to modify or replace any part of it.
"""


class RCCarEnvTrainWrapper(gym.Wrapper):
    def __init__(self, base_env, max_steer, min_speed, max_speed, time_limit):
        super().__init__(base_env)
        self.base_env = base_env
        self.max_steer = max_steer
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.time_limit = time_limit

        # perform one reset to infer scan size and set spaces
        _, _, scan_sample = self.base_env.reset()[0]
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=scan_sample.shape, dtype=np.float32)

        low = np.array([-self.max_steer, self.min_speed], dtype=np.float32)
        high = np.array([self.max_steer, self.max_speed], dtype=np.float32)
        self.action_space = Box(low=low, high=high, shape=(2,), dtype=np.float32)

        self.elapsed_steps = 0

        """
        TODO: Freely define attributes, methods, etc.
        """
        self.prev_waypoint = 0
        self.prev_steer = 0
        
        # Initialize waypoints for distance computation
        # Access waypoints from base_env which is RCCarWrapper
        self.waypoints = None
        self.track_width = None  # Track width in meters
        self._init_waypoints()
        
        # Visualization settings
        self.visualize = True  # Set to True to enable visualization
        self.visualize_every_n_steps = 1  # Visualize every N steps
        self.visualization_save_dir = "visualization"  # Directory to save visualizations
    
    def _init_waypoints(self):
        """Initialize waypoints and track width from the base environment.
        
        IMPORTANT: Uses the adjusted waypoints from unwrapped env (same as pid_control.py).
        These waypoints are adjusted for obstacles and match the actual track the vehicle follows.
        """
        # Use adjusted waypoints from unwrapped env (includes obstacle adjustments)
        # Same approach as pid_control.py line 234: env._env.unwrapped.waypoints[:, :2]
        # These waypoints are (N, 3) with [x, y, vx], extract only [x, y]
        unwrapped_waypoints = self.base_env._env.unwrapped.waypoints
        if unwrapped_waypoints is not None and len(unwrapped_waypoints) > 0:
            if unwrapped_waypoints.shape[1] == 3:
                # Extract only x, y coordinates (ignore velocity vx)
                self.waypoints = unwrapped_waypoints[:, :2].copy()  # (N, 2) array of [x, y] waypoints
            elif unwrapped_waypoints.shape[1] == 2:
                self.waypoints = unwrapped_waypoints.copy()
            else:
                print(f"[Warning] Unexpected waypoint shape: {unwrapped_waypoints.shape}, using base_env.waypoints")
                self.waypoints = self.base_env.waypoints  # Fallback
        else:
            # Fallback to centerline waypoints if adjusted waypoints not available
            print("[Warning] Unwrapped waypoints not available, using base_env.waypoints")
            self.waypoints = self.base_env.waypoints  # (N, 2) array of [x, y] waypoints
        
        # Access track width from track specification
        self.track_width = self.base_env._env.unwrapped.track.spec.width
        
        # print(f"[Wrapper] Initialized waypoints: shape={self.waypoints.shape}, track_width={self.track_width:.3f}m")
        # print(f"[Wrapper] Waypoint range: x=[{self.waypoints[:, 0].min():.2f}, {self.waypoints[:, 0].max():.2f}], "
        #       f"y=[{self.waypoints[:, 1].min():.2f}, {self.waypoints[:, 1].max():.2f}]")
        # print(f"[Wrapper] Using adjusted waypoints from unwrapped env: {unwrapped_waypoints is not None}")
    
    def enable_visualization(self, save_dir=None, every_n_steps=50):
        """Enable visualization of distance to waypoint.
        
        Args:
            save_dir: Directory to save visualization images (optional)
            every_n_steps: Visualize every N steps (default: 50)
        """
        self.visualize = True
        self.visualization_save_dir = save_dir
        self.visualize_every_n_steps = every_n_steps
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        print(f"[Wrapper] Visualization enabled: save_dir={save_dir}, every_n_steps={every_n_steps}")
    
    def disable_visualization(self):
        """Disable visualization."""
        self.visualize = False
        print("[Wrapper] Visualization disabled")
    
    def visualize_distance_to_waypoint(self, current_pos, min_dist_to_waypoint, tolerance, closest_waypoint_idx=None, save_path=None):
        """
        Visualize the vehicle position, waypoints, and distance computation.
        
        Args:
            current_pos: Current vehicle position (2,) [x, y]
            min_dist_to_waypoint: Minimum distance to waypoint
            tolerance: Tolerance threshold for penalty
            closest_waypoint_idx: Index of closest waypoint (optional)
            save_path: Path to save the visualization (optional)
        """
        if not MATPLOTLIB_AVAILABLE:
            return
        
        try:
            # Get track and map information
            track = self.base_env._env.unwrapped.track
            map_img = track.occupancy_map
            map_resolution = track.spec.resolution
            map_origin = track.spec.origin
            
            # Create figure
            fig, ax = plt.subplots(figsize=(12, 12))
            
            # Display map image
            extent = [
                map_origin[0],
                map_origin[0] + map_img.shape[1] * map_resolution,
                map_origin[1],
                map_origin[1] + map_img.shape[0] * map_resolution
            ]
            ax.imshow(map_img, cmap='gray', origin='lower', extent=extent, alpha=0.6)
            
            # Plot waypoints
            if self.waypoints is not None and len(self.waypoints) > 0:
                ax.plot(self.waypoints[:, 0], self.waypoints[:, 1], 
                       'b-', linewidth=1.5, alpha=0.7, label='Waypoints (Centerline)')
                
                # Highlight closest waypoint
                if closest_waypoint_idx is not None:
                    closest_wp = self.waypoints[closest_waypoint_idx]
                    ax.plot(closest_wp[0], closest_wp[1], 
                           'ro', markersize=12, label='Closest Waypoint')
                    
                    # Draw line from vehicle to closest waypoint
                    ax.plot([current_pos[0], closest_wp[0]], 
                           [current_pos[1], closest_wp[1]], 
                           'r--', linewidth=2, alpha=0.8, label=f'Distance: {min_dist_to_waypoint:.3f}m')
            
            # Plot vehicle position
            ax.plot(current_pos[0], current_pos[1], 
                   'g*', markersize=20, label='Vehicle Position')
            
            # Draw tolerance circle around vehicle
            circle = patches.Circle(
                (current_pos[0], current_pos[1]), 
                radius=tolerance, 
                color='green', 
                fill=False, 
                linestyle='--',
                linewidth=2,
                alpha=0.6,
                label=f'Tolerance Zone ({tolerance:.2f}m)'
            )
            ax.add_patch(circle)
            
            # Draw distance circle if beyond tolerance
            if min_dist_to_waypoint > tolerance:
                circle_penalty = patches.Circle(
                    (current_pos[0], current_pos[1]), 
                    radius=min_dist_to_waypoint, 
                    color='red', 
                    fill=False, 
                    linestyle=':',
                    linewidth=2,
                    alpha=0.5,
                    label=f'Distance to Waypoint ({min_dist_to_waypoint:.2f}m)'
                )
                ax.add_patch(circle_penalty)
            
            # Add text information
            info_text = (
                f"Distance to closest waypoint: {min_dist_to_waypoint:.3f}m\n"
                f"Tolerance: {tolerance:.3f}m\n"
                f"Track width: {self.track_width:.3f}m\n"
                f"Penalty active: {min_dist_to_waypoint > tolerance}"
            )
            ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
                   fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            ax.set_aspect('equal')
            ax.set_title(f'Distance to Waypoint Visualization (Step {self.elapsed_steps})', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('X (m)', fontsize=12)
            ax.set_ylabel('Y (m)', fontsize=12)
            ax.legend(loc='upper right', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save the figure if save_path is provided
            if save_path is not None:
                os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"[Visualization] Saved to {save_path}")
            
            plt.close(fig)  # Close to avoid memory issues
            
        except Exception as e:
            print(f"[Warning] Could not visualize distance: {e}")
            import traceback
            traceback.print_exc()

    def reset(self, **kwargs):
        # init waypoint tracking
        self.elapsed_steps = 0

        obs, info = self.base_env.reset(**kwargs)
        _, _, scan = obs

        """
        TODO: Freely reset attributes, etc.
        """
        self.prev_waypoint = info.get("waypoint", 0)
        
        # Ensure waypoints and track width are initialized (in case they weren't available during __init__)
        # Also re-initialize waypoints after reset in case they were adjusted for obstacles
        self._init_waypoints()

        return scan, info

    def step(self, action):
        raw_steer = np.clip(action[0], -1.0, 1.0)
        steer = raw_steer * self.max_steer

        raw_speed = np.clip(action[1], -1.0, 1.0)
        speed = self.min_speed + ((raw_speed + 1.0) / 2.0) * (self.max_speed - self.min_speed)

        # steer = np.clip(action[0], -self.max_steer, self.max_steer)
        # speed = np.clip(action[1], self.min_speed, self.max_speed)
        wrapped_action = np.array([[steer, speed]], dtype=np.float32)

        obs, _, terminate, truncated, info = self.base_env.step(wrapped_action)
        pos, yaw, scan = obs  # Extract position and yaw from observation
        current_pos = pos[0]  # Get first agent's position (x, y)

        """
        TODO: Freely define reward
        """

        reward = 0.0

        # # 0. Default penalty. This will encourage the agent to move faster.
        # reward -= 1

        # # 1. Negative reward based on distance from closest waypoint
        # # Exponentially increasing penalty with tolerance when close
        # if self.waypoints is not None:
        #     # Compute distance to all waypoints
        #     dpos = self.waypoints - current_pos  # (N, 2)
        #     dists = np.linalg.norm(dpos, axis=-1)  # (N,)
        #     min_dist_to_waypoint = np.min(dists)  # Distance to closest waypoint
        #     closest_waypoint_idx = np.argmin(dists)  # Index of closest waypoint
            
        #     # Tolerance zone: no penalty within a fraction of track width
        #     # Based on track generation: WIDTH = 6.0m (total track width)
        #     # Tolerance set to a fraction of track width
        #     if self.track_width is not None:
        #         tolerance = self.track_width * 0.2  # 20% of track width (1.2m for 6.0m wide track)
        #     else:
        #         tolerance = 0.5  # Default fallback if track width not available
            
        #     # Visualization
        #     if self.visualize and self.elapsed_steps % self.visualize_every_n_steps == 0:
        #         save_path = None
        #         if self.visualization_save_dir:
        #             save_path = os.path.join(self.visualization_save_dir, 
        #                                    f"distance_viz_step_{self.elapsed_steps:05d}.png")
        #         self.visualize_distance_to_waypoint(
        #             current_pos, min_dist_to_waypoint, tolerance, 
        #             closest_waypoint_idx, save_path
        #         )
            
        #     # terminate if distance is too large
        #     if min_dist_to_waypoint > 4.0:  # If distance > 10m, something might be wrong
        #         # print(f"[WARNING] Very large distance to waypoint terminating: {min_dist_to_waypoint:.3f}m")
        #         terminate = True
            
        #     if min_dist_to_waypoint > tolerance:
        #         # Exponential penalty: exp(alpha * (distance - tolerance)) - 1
        #         # Stronger penalty as distance increases exponentially
        #         alpha = 0.5  # Exponential scaling factor
        #         distance_penalty = np.exp(alpha * (min_dist_to_waypoint - tolerance)) - 1.0
        #         reward -= distance_penalty * 0.5  # Scale factor for reward magnitude
        #         # print(f"min_dist_to_waypoint: {min_dist_to_waypoint:.3f}m")
        #         # print(f"tolerance: {tolerance:.3f}m")
        #         # print(f"distance_penalty: {distance_penalty:.3f}")
        #         # print(f"closest_waypoint_idx: {closest_waypoint_idx}, waypoint: {self.waypoints[closest_waypoint_idx]}")
        #         # print(f"current_pos: {current_pos}")

        # # 2. Negative reward for collision/termination
        # if terminate:
        #     reward -= 20.0
        #     # print(f"terminate: {terminate}")

        # # 3. Waypoint reward (progress through checkpoints)
        # current_waypoint = int(info.get("waypoint", 0))
        # if current_waypoint > self.prev_waypoint:
        #     reward += (current_waypoint - self.prev_waypoint) * 10.0
        #     # print(f"waypoint reward: {current_waypoint - self.prev_waypoint}")
        #     self.prev_waypoint = current_waypoint
        
        # # 4. Speed reward - closer to max_speed gives larger reward
        # # Reward increases quadratically as speed approaches max_speed
        # # speed_normalized = (speed - self.min_speed) / (self.max_speed - self.min_speed)  # [0, 1]
        # # speed_reward = (speed_normalized ** 2) * 2.0  # Quadratic: more reward near max_speed
        # # reward += speed_reward
        # # penalize slow speed
        # speed_diff_normalized = (self.max_speed - speed) / (self.max_speed - self.min_speed)  # [0, 1]
        # reward -= speed_diff_normalized ** 2 * 2.0
        # # print(f"speed reward: {speed_reward}")
        # # print(f"reward: {reward}")

        # self.elapsed_steps += 1
        # if self.elapsed_steps * 0.01 > self.time_limit: 
        #      truncated = True
        # 1. Give default negative reward. This will penalize the time
        if not terminate:
            reward += 0.1

        # 2. Waypoint reward
        current_waypoint = int(info.get("waypoint", 0))
        if current_waypoint > self.prev_waypoint:
            reward += (current_waypoint - self.prev_waypoint) * 10.0
            self.prev_waypoint = current_waypoint
        
        # 3. speed reward.
        reward += ((speed - self.min_speed) / (self.max_speed - self.min_speed)) * 1.0
        # reward = 1.0 * (self.max_speed - speed) ** 2

        # 4. 부드러움 페널티
        steer_diff = abs(steer - self.prev_steer)
        reward -= (steer_diff ** 2) * 0.5 # 0.25
        self.prev_steer = steer

        # 5. 횡가속도 페널티
        # This penalty is the main culprit that slows down the speed.
        lateral_force = abs(steer) * speed
        reward -= lateral_force * 0.1  # 0.05
        
        # 6. 벽 회피 페널티
        min_dist = np.min(scan)
        safe_margin = 0.5
        if min_dist < safe_margin: 
            penalty_score = (safe_margin - min_dist) * 10.0
            reward -= penalty_score ** 2
            
            # 위험한데 속도까지 빠르면 추가 응징
            if speed > self.max_speed * 0.75:
                reward -= 2.0
        
        # 7. 전방 주시 감속 페널티 (Forward Collision Warning)
        # Lidar의 정면 구간(중앙 10개 정도)을 봅니다.
        mid_idx = len(scan) // 2
        # 정면 10~20도 부채꼴 범위의 평균 거리 계산
        front_dist = np.mean(scan[mid_idx-5 : mid_idx+5])
        
        # "앞에 벽이 2.5m 안으로 들어왔는데 속도가 3.0 이상이다?" -> 감점 폭탄
        # 코너 진입 직전이나 급커브 앞에서 브레이크를 밟게 만듭니다.
        if front_dist < 2.5 and speed > 3.0:
            # 거리가 가까울수록, 속도가 빠를수록 페널티 증가
            brake_penalty = (3.0 - front_dist) * (speed - 3.0) * 2.0
            reward -= brake_penalty

        # 8. 충돌/종료 페널티
        if terminate:
            reward -= 20.0

        self.elapsed_steps += 1
        if self.elapsed_steps * 0.01 > self.time_limit: 
             truncated = True

        return scan, reward, terminate, truncated, info
