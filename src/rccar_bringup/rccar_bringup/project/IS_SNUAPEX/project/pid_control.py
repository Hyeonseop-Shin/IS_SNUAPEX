import os
import time
import argparse
import numpy as np
from ruamel.yaml import YAML
from easydict import EasyDict

import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_prefix

from message.msg import Result, Query
from rccar_gym.env_wrapper import RCCarWrapper
from rccar_gym.envs.track import Track

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


def visualize_waypoints_and_obstacles(env, original_centerline, adjusted_waypoints, obstacles, map_name, save_dir=None):
    """
    Visualize the map with original centerline, adjusted waypoints, and obstacles.
    
    Args:
        env: The RCCarWrapper environment
        original_centerline: Original track centerline (N, 2)
        adjusted_waypoints: Adjusted waypoints (N, 2)
        obstacles: Obstacle poses (M, 3) with [x, y, theta]
        map_name: Name of the map for the title
        save_dir: Directory to save the visualization (optional)
    """
    try:
        # Get track and map information
        track = env._env.unwrapped.track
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
        
        # Plot original centerline
        ax.plot(original_centerline[:, 0], original_centerline[:, 1], 
                'b--', linewidth=1.5, alpha=0.5, label='Original Centerline')
        
        # Plot adjusted waypoints
        ax.plot(adjusted_waypoints[:, 0], adjusted_waypoints[:, 1], 
                'g-', linewidth=2, label='Adjusted Waypoints (Racing Line)')
        
        # Plot obstacles
        if obstacles is not None and len(obstacles) > 0:
            for i, obs in enumerate(obstacles):
                circle = patches.Circle(
                    (obs[0], obs[1]), 
                    radius=0.3, 
                    color='red', 
                    fill=True, 
                    alpha=0.7,
                    label='Obstacles' if i == 0 else ''
                )
                ax.add_patch(circle)
        
        # Mark start position
        ax.plot(adjusted_waypoints[0, 0], adjusted_waypoints[0, 1], 
                'go', markersize=10, label='Start')
        
        ax.set_aspect('equal')
        ax.set_title(f'Waypoint Adjustment for {map_name}', fontsize=14, fontweight='bold')
        ax.set_xlabel('X (m)', fontsize=12)
        ax.set_ylabel('Y (m)', fontsize=12)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the figure if save_dir is provided
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{map_name}_waypoints_visualization.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"[Visualization] Saved to {save_path}")
        
        plt.show(block=False)
        plt.pause(2)  # Display for 2 seconds
        
        print(f"[Visualization] Map: {map_name}")
        print(f"  - Original waypoints: {len(original_centerline)}")
        print(f"  - Adjusted waypoints: {len(adjusted_waypoints)}")
        print(f"  - Obstacles: {len(obstacles) if obstacles is not None else 0}")
        
        # Calculate adjustment statistics
        if len(original_centerline) == len(adjusted_waypoints):
            adjustments = np.linalg.norm(adjusted_waypoints - original_centerline, axis=1)
            max_adj = np.max(adjustments)
            mean_adj = np.mean(adjustments)
            print(f"  - Max waypoint shift: {max_adj:.3f}m")
            print(f"  - Mean waypoint shift: {mean_adj:.3f}m")
            print(f"  - Waypoints adjusted: {np.sum(adjustments > 0.01)}/{len(adjustments)}")
        
    except Exception as e:
        print(f"[Warning] Could not visualize waypoints: {e}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', default=42, type=int, help="Set seed number.")
    parser.add_argument("--env_config", default="configs/env.yaml", type=str, help="Path to environment config file (.yaml)") # or ../..
    parser.add_argument("--dynamic_config", default="configs/dynamic.yaml", type=str, help="Path to dynamic config file (.yaml)") # or ../..
    parser.add_argument("--render", default=True, action='store_true', help="Whether to render or not.")
    parser.add_argument("--no_render", default=False, action='store_true', help="No rendering.")
    parser.add_argument("--save", default=False, action='store_true', help="Whether save trajectory or not") # for Project 1
    parser.add_argument("--traj_dir", default="trajectory", type=str, help="Relative path of saved trajectory") # for Project 1
    parser.add_argument("--perturb", default=False, action='store_true')
    parser.add_argument("--num_obstacles", default=10, type=int, help="number of obstacles spawned inside track") # note that in order to spawn different obstacles you need to change the seed

    args = parser.parse_args()
    args = EasyDict(vars(args))
    
    # render
    if args.no_render:
        args.render = False
    
    ws_path = os.path.join(get_package_prefix('rccar_bringup'), "../..")
    
    # map files
    args.maps = os.path.join(ws_path, 'maps')
    args.maps = [map for map in os.listdir(args.maps) if os.path.isdir(os.path.join(args.maps, map))]
    
    # configuration files
    args.env_config = os.path.join(ws_path, args.env_config)
    args.dynamic_config = os.path.join(ws_path, args.dynamic_config)
    
    with open(args.env_config, 'r') as f:
        task_args = EasyDict(YAML().load(f))
    with open(args.dynamic_config, 'r') as f:
        dynamic_args = EasyDict(YAML().load(f))

    args.update(task_args)
    args.update(dynamic_args)
    
    # Trajectory & Model Path
    project_path = os.path.join(ws_path, f"src/rccar_bringup/rccar_bringup")
    args.traj_dir = os.path.join(project_path, args.traj_dir)

    return args


class PurePursuit(Node):
    def __init__(self, args):
        super().__init__(f"pid_control_node")
        self.args = args
        self.query_sub = self.create_subscription(Query, "/query", self.query_callback, 10)
        self.result_pub = self.create_publisher(Result, "/result", 10)

        self.dt = args.timestep
        self.max_speed = args.max_speed
        self.min_speed = args.min_speed
        self.max_steer = args.max_steer
        self.maps = args.maps 
        self.render = args.render
        self.time_limit = 180.0
        
        self.lookahead = 10
        
        self.save = args.save
        self.traj_dir = args.traj_dir
        
        ###################################################
        ########## YOU CAN ONLY CHANGE THIS PART ##########
        """ 
            Setting hyperparameter
            Recommend tuning PID coefficient P->D->I order.
            Also, Recommend set Ki extremely low.
        """
        self.Kp = 0.5
        self.Ki = 0.01
        self.Kd = 0.01

        self.perturb_prob = 0.4
        ###################################################
        ###################################################
        self.get_logger().info(">>> Running PreProject 3")

    def query_callback(self, query_msg):
        
        id = query_msg.id
        team = query_msg.team
        map = query_msg.map
        trial = query_msg.trial
        exit = query_msg.exit 
        
        result_msg = Result()
        
        START_TIME = time.time()
            
        try:            
            if map not in self.maps:
                END_TIME = time.time()
                result_msg.id = id
                result_msg.team = team
                result_msg.map = map
                result_msg.trial = trial
                result_msg.time = END_TIME - START_TIME
                result_msg.waypoint = 0
                result_msg.n_waypoints = 20
                result_msg.success = False
                result_msg.fail_type = "Invalid Track"
                self.get_logger().info(">>> Invalid Track")
                self.result_pub.publish(result_msg)
                return
            
            self.get_logger().info(f"[{team}] START TO EVALUATE! MAP NAME: {map}")
            
            ### New environment
            env = RCCarWrapper(args=self.args, maps=[map], render_mode="human_fast" if self.render else None)
            track = env._env.unwrapped.track
            if self.render:
                env.unwrapped.add_render_callback(track.centerline.render_waypoints)
            
            obs, _ = env.reset(seed=self.args.seed)
            
            # Get original centerline and adjusted waypoints
            original_centerline = np.stack([track.centerline.xs, track.centerline.ys]).T
            adjusted_waypoints = env._env.unwrapped.waypoints[:, :2]  # Extract (x, y) only
            obstacles = env._env.unwrapped.static_poses  # Obstacle positions
            
            # Visualize the waypoint adjustment
            if self.render:
                visualize_waypoints_and_obstacles(env, original_centerline, adjusted_waypoints, 
                                                 obstacles, map, save_dir=self.traj_dir)
            
            # Use adjusted waypoints for PID control
            waypoints = adjusted_waypoints
            N = waypoints.shape[0]
            
            # Unpack observations
            pos_array, yaw_array, scan = obs
            pos = pos_array[0]  # Extract first agent's position (x, y)
            yaw = yaw_array[0]  # Extract first agent's yaw angle
            
            prev_err = None
            curr_err = None
            sum_err = 0.0

            step = 0
            terminate = False
            
            ###################################################
            ################## For Project1 ###################
            """
            Freely define data structure to save trajectories.
            You have to save 'scan' and 'action(steer, speed)' information.
            Followings are some examples.
            """
            obs_list = [] # use scan as observation data
            act_list = [] # save action data
            ###################################################
            ###################################################

            while True:  
                ###################################################
                ########## YOU CAN ONLY CHANGE THIS PART ##########
                """ 
                1) Find nearest waypoint from a rccar
                2) Calculate error between the rccar heading and the direction vector between the lookahead waypoint and the rccar
                3) Determine input steering of the rccar using PID controller
                4) Calculate input velocity of the rccar appropriately in terms of input steering
                """

                steer = 0
                speed = 0

                # update prev_err
                prev_err = curr_err

                # Find nearest waypoint from a rccar and determine the lookahead waypoint
                dists = np.linalg.norm(waypoints - pos, axis=1)
                nearest_idx = np.argmin(dists)
                lookahead_idx = (nearest_idx + self.lookahead) % N
                lookahead_point = waypoints[lookahead_idx]

                # Calculate error between the rccar heading and the direction vector between the lookahead waypoint and the rccar
                direction_vector = lookahead_point - pos
                direction_angle = np.arctan2(direction_vector[1], direction_vector[0])
                curr_err = direction_angle - yaw
                curr_err = (curr_err + np.pi) % (2 * np.pi) - np.pi  # Normalize to [-pi, pi]
                
                # PID control
                if prev_err is None:    
                    prev_err = curr_err
                sum_err += curr_err * self.dt
                diff_err = (curr_err - prev_err) / self.dt
                steer = self.Kp * curr_err + self.Ki * sum_err + self.Kd * diff_err
                steer = np.clip(steer, -self.max_steer, self.max_steer)

                # Calculate input velocity of the rccar appropriately in terms of input steering
                # speed = self.max_speed * (1 - abs(steer) / self.max_steer)
                # speed = np.clip(speed, self.min_speed, self.max_speed)
                speed = self.max_speed
                

                # Save scan and action data
                obs_list.append(scan)
                act_list.append([steer, speed])
                
                front = scan[719 // 2]
                perturb = self.args.perturb and np.random.random() < self.perturb_prob and front > 1.5
                if perturb:
                    steer = np.random.uniform(-self.max_steer, self.max_steer)

                ###################################################
                ###################################################
                obs, _, terminate, _, info = env.step(np.array([[steer, speed]]))  # 2D array (1, 2)
                pos_array, yaw_array, scan = obs
                pos = pos_array[0]  # Extract first agent's position (x, y)
                yaw = yaw_array[0]  # Extract first agent's yaw angle
                # if step % 10 == 0:
                #     print(step)
                step += 1
                
                if self.render:
                    env.render()

                if time.time() - START_TIME > self.time_limit:
                    END_TIME = time.time()
                    result_msg.id = id
                    result_msg.team = team
                    result_msg.map = map
                    result_msg.trial = trial
                    result_msg.time = step * self.dt
                    result_msg.waypoint = info['waypoint']
                    result_msg.n_waypoints = 20
                    result_msg.success = False
                    result_msg.fail_type = "Time Out"
                    self.get_logger().info(">>> Time Out: {}".format(map))
                    self.result_pub.publish(result_msg)
                    env.close()
                    break

                if terminate:
                    END_TIME = time.time()
                    result_msg.id = id
                    result_msg.team = team
                    result_msg.map = map
                    result_msg.trial = trial
                    result_msg.time = step * self.dt 
                    result_msg.waypoint = info['waypoint']
                    result_msg.n_waypoints = 20
                    if info['waypoint'] == 20:
                        result_msg.success = True
                        result_msg.fail_type = "-"
                        self.get_logger().info(">>> Success: {}".format(map))
                    else:
                        result_msg.success = False
                        result_msg.fail_type = "Collision"
                        self.get_logger().info(">>> Collision: {}".format(map))
                    if self.save and result_msg.success:
                        os.makedirs(self.traj_dir, exist_ok=True)
                        ###################################################
                        ################## For Project1 ###################
                        """
                        Save trajectory when terminated at 'args.traj_dir'.
                        your save file should be .pkl format
                        """
                        
                        traj_path = f"{self.traj_dir}/{team}_{map}_trial{trial}.pkl"
                        import pickle
                        with open(traj_path, 'wb') as f:
                            pickle.dump({'obs': obs_list, 'act': act_list}, f)

                        ###################################################
                        ###################################################
                        self.get_logger().info(">>> map {} trajectory saved in {}".format(map, traj_path))
                    self.result_pub.publish(result_msg)
                    env.close()
                    break
        except Exception as e:
            END_TIME = time.time()
            result_msg.id = id
            result_msg.team = team
            result_msg.map = map
            result_msg.trial = trial
            result_msg.time = END_TIME - START_TIME
            result_msg.waypoint = 0
            result_msg.n_waypoints = 20
            result_msg.success = False
            result_msg.fail_type = "Script Error"
            self.get_logger().error(">>> Script Error - " + str(e))
            self.result_pub.publish(result_msg)
        
        if exit:
            rclpy.shutdown()
        return

def main():
    args = get_args()
    rclpy.init()
    node = PurePursuit(args)
    rclpy.spin(node)


if __name__ == '__main__':
    main()

