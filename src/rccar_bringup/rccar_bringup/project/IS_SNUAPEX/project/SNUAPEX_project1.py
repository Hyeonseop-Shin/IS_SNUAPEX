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
from geometry_msgs.msg import Pose2D
from rccar_gym.env_wrapper import RCCarWrapper

from sklearn.utils import shuffle
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from joblib import dump, load
import traceback

###################################################
########## YOU MUST CHANGE THIS PART ##############

TEAM_NAME = "SNUAPEX"

###################################################
###################################################


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', default=42, type=int, help="Set seed number.")
    parser.add_argument("--env_config", default="configs/env.yaml", type=str, help="Path to environment config file (.yaml)") # or ../..
    parser.add_argument("--dynamic_config", default="configs/dynamic.yaml", type=str, help="Path to dynamic config file (.yaml)") # or ../..
    parser.add_argument("--render", default=True, action='store_true', help="Whether to render or not.")
    parser.add_argument("--no_render", default=False, action='store_true', help="No rendering.")
    parser.add_argument("--mode", default='val', type=str, help="Whether train new model or not")
    parser.add_argument("--traj_dir", default="trajectory", type=str, help="Saved trajectory path relative to 'IS_TEAMNAME/project/'") #you can change the path where your trajecotry file is saved
    parser.add_argument("--model_dir", default="model", type=str, help="Model path relative to 'IS_TEAMNAME/project/'")
    
    ###################################################
    ########## YOU CAN ONLY CHANGE THIS PART ##########
    """
    Change the name as you want.
    Note that this will used for evaluation by the server as well.
    """
    parser.add_argument("--model_name", default="default_model.pkl", type=str, help="model name to save and use")
    ###################################################
    ###################################################
    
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
    project_path = os.path.join(ws_path, f"src/rccar_bringup/rccar_bringup/project/IS_{TEAM_NAME}/project")
    args.traj_dir = os.path.join(project_path, args.traj_dir)
    args.model_dir = os.path.join(project_path, args.model_dir)
    args.model_path = os.path.join(args.model_dir, args.model_name)

    return args


class GaussianProcess(Node):
    def __init__(self, args):
        super().__init__(f"{TEAM_NAME}_project1")
        self.args = args
        self.mode = args.mode

        self.query_sub = self.create_subscription(Query, "/query", self.query_callback, 10)
        self.result_pub = self.create_publisher(Result, "/result", 10)
        self.pose_pub = self.create_publisher(Pose2D, f"/{TEAM_NAME}/agent_pose", 10)

        self.dt = args.timestep
        self.max_speed = args.max_speed
        self.min_speed = args.min_speed
        self.max_steer = args.max_steer
        self.maps = args.maps
        self.render = args.render
        self.time_limit = 180.0

        self.traj_dir = args.traj_dir
        self.model_dir = args.model_dir
        self.model_name = args.model_name
        self.model_path = args.model_path
        
        ###################################################
        ########## YOU CAN ONLY CHANGE THIS PART ##########
        """
        1) Choose the maps to use for training as expert demonstration. You can add more maps for training 
        2) Define your model and other configurations for pre/post-processing.
        """
        self.train_maps = ['map18', 'map20', 'map21', 'map26', 'map28', 'map31', 
            'map39', 'map54', 'map62', 'map66', 'map68', 'map83', 
            'map91', 'map93']
        self.obs_num = 9
        self.max_obs_value = 4
        self.kernel = C(1.0, (1e-2, 1e2)) * RBF(1, (1e-4, 1e2))
        self.alpha = 1e-2
        self.model = GaussianProcessRegressor(
            kernel=self.kernel, 
            alpha=self.alpha,
            normalize_y=False, 
            n_restarts_optimizer=0
        )
        ###################################################
        ###################################################
        
        self.load()
        self.get_logger().info(">>> Running Project 1 for TEAM {}".format(TEAM_NAME))
        
    def train(self):
        self.get_logger().info(">>> Start model training")
        
        ###################################################
        ########## YOU CAN ONLY CHANGE THIS PART ##########
        """
        1) load your expert demonstration.
        2) Fit GP model, which gets lidar observation as input, and gives action as output.
           We recommend to pre/post-process observations and actions for better performance (e.g. normalization).
        """

        import pickle
        def cleaning_obs(obs, max_obs=1e3):
            obs = np.nan_to_num(obs, nan=0.0, posinf=1e3, neginf=0.0)
            obs = np.clip(obs, 0.0, max_obs)
            return obs
        
        def data_downsample(X, n=5):
            D = X.shape[1]
            idx = np.linspace(0, D-1, n).round().astype(int)
            return cleaning_obs(X[:, idx], max_obs=self.max_obs_value)
        
        def _load_pkl(pkl_path, precision=np.float32):
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
            obs = np.array(data['obs']).astype(precision)
            act = np.array(data['act']).astype(precision)
            return data_downsample(obs, n=self.obs_num), act
        

        def normalize(X, eps=1e-8, max_value=None):
            if max_value is not None:
                valid_mask = X < max_value
                clipped = np.where(valid_mask, X, np.nan)  # replace invalid with NaN
            else:
                clipped = X
            X_mean = np.nanmean(clipped, axis=0)
            X_std  = np.nanstd(clipped, axis=0) + eps
            X_norm = (X - X_mean) / X_std
            return X_norm, X_mean, X_std

        
        def get_extreme_corner_data(data_num=2000):
            extreme_corners = {
                'map1': [(1910, 2450), (3390, 3540), (4380, 4580)],
                'map2': [(0, 320), (2040, 2120), (3350, 3600)],
                'map3': [(1880, 2000), (3610, 3770), (4530, 4770)],
                'map4': [(1870, 2150), (3210, 3570)],
                'map5': [(0, 390), (1730, 1960), (2750, 2880), (3490, 3650)],
                'map6': [(2700, 2930)],
                'map7': [],
                'map8': [(4440, 4590)],
                'map9': [(2870, 3320)],
                'map10': []
            }

            obs_segments = list()
            act_segments = list()
            for map_number, corner_idx_pair in extreme_corners.items():
                map_path = os.path.join(self.traj_dir, f"SNUAPEX_{map_number}_trial1.pkl")
                obs, act = _load_pkl(map_path)

                for start, end in corner_idx_pair:
                    obs_segments.append(obs[start:end])
                    act_segments.append(act[start:end])
                
            obs_segments = np.concatenate(obs_segments, axis=0)
            act_segments = np.concatenate(act_segments, axis=0)
            obs_segments, act_segments = shuffle(obs_segments, act_segments)

            return obs_segments[:data_num, :], act_segments[:data_num, :]


        def get_steer_filter(act, threshold=0.02):
            mask = act[:, 0] > threshold
            return mask


        def get_steer_data(data_num=2000, perturb=False, threshold=0.02, hard=False, seed=self.args.seed):
            obs_segments = list()
            act_segments = list()
            # using_map = ['map5', 'map7'] if perturb else [f"map{i}" for i in range(1, 11)]
            hard_map = ['map31', 'map91']
            using_map = hard_map if hard else [map for map in self.train_maps if not map in hard_map]
            # using_map = [f"map{i}" for i in range(11, 31)]

            for map_number in using_map:
                map_path = os.path.join(self.traj_dir, f"SNUAPEX_{map_number}_trial{2 if perturb else 1}.pkl")
                obs, act = _load_pkl(map_path)

                obs_segments.append(obs)
                act_segments.append(act)

            obs_segments = np.concatenate(obs_segments, axis=0)
            act_segments = np.concatenate(act_segments, axis=0)

            steer_filter = get_steer_filter(act_segments, threshold=threshold)
            obs = obs_segments[steer_filter]
            act = act_segments[steer_filter]

            obs, act = shuffle(obs, act, random_state=seed)
            return obs[:data_num, :], act[:data_num, :]
        
        def get_inverse_data(obs, act):
            return obs[:, ::-1], -act


        # steer_obs, steer_act = get_steer_data(data_num=0, perturb=False)
        # corner_obs, corner_act = get_extreme_corner_data(data_num=0)
        perturb_obs1, perturb_act1 = get_steer_data(data_num=800, perturb=True, threshold=0.02)
        perturb_obs2, perturb_act2 = get_steer_data(data_num=800, perturb=False, threshold=0.02, seed=123, hard=True)
        # steer_obs, steer_act = get_steer_data(data_num=700, perturb=True, threshold=0.06, hard=True)

        # obs = np.concatenate([corner_obs, perturb_obs, steer_obs], axis=0)
        # act = np.concatenate([corner_act, perturb_act, steer_act], axis=0)

        obs = np.concatenate([perturb_obs1, perturb_obs2, ], axis=0)
        act = np.concatenate([perturb_act1, perturb_act2, ], axis=0)
        # obs = np.concatenate([perturb_obs,], axis=0)
        # act = np.concatenate([perturb_act,], axis=0)
        obs_inv, act_inv = get_inverse_data(obs, act)
        obs_all = np.concatenate([obs, obs_inv], axis=0)
        act_all = np.concatenate([act, act_inv], axis=0)
        obs_all, act_all = shuffle(obs_all, act_all, random_state=self.args.seed)

        self.get_logger().info(f">>> Loaded {obs_all.shape[0]} samples (X dim={obs_all.shape[1]})")

        obs_norm, obs_mean, obs_std = normalize(obs_all, max_value=self.max_obs_value)
        action_norm, action_mean, action_std = normalize(act_all)
        action_norm = action_norm[:, 0].ravel()
        self.get_logger().info(">>> Fitting Gaussian Process ...")
        self.model.fit(obs_norm, action_norm)
        
        ###################################################
        ###################################################

        os.makedirs(self.model_dir, exist_ok=True)

        ###################################################
        ########## YOU CAN ONLY CHANGE THIS PART ##########
        """
        Save the file containing trained model and configuration for pre/post-processing.
        """

        artifact = {
            "model": self.model,
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "act_mean": action_mean,
            "act_std": action_std,
            "train_maps": list(getattr(self, "train_maps", [])),
            "meta": {
                "alpha": getattr(self, "alpha", None),
                "timestamp": time.time(),
            },
        }
        self.obs_mean = obs_mean
        self.obs_std = obs_std
        self.action_mean = action_mean
        self.action_std = action_std

        dump(artifact, self.model_path)
        self.get_logger().info(f">>> Trained model saved to: {self.model_path}")

        ###################################################
        ###################################################
        
        self.get_logger().info(">>> Trained model {} is saved".format(self.model_name))
        
            
    def load(self):
        if self.mode == 'val':
            assert os.path.exists(self.model_path)
            ###################################################
            ########## YOU CAN ONLY CHANGE THIS PART ##########
            """
            Load the trained model and configurations for pre/post-processing.
            """

            os.makedirs(self.model_dir, exist_ok=True)
            assert os.path.exists(self.model_path)


            artifact = load(self.model_path)

            # restore model and preprocessing stats
            self.model = artifact["model"]
            self.obs_mean = artifact["obs_mean"]
            self.obs_std = artifact["obs_std"]
            self.action_mean = artifact["act_mean"]
            self.action_std = artifact["act_std"]

            # optional metadata
            self.train_maps = artifact.get("train_maps", [])
            self.meta = artifact.get("meta", {})
            
            
            ###################################################
            ###################################################
        elif self.mode == 'train':
            self.train()
        else:
            raise AssertionError("mode should be one of 'train' or 'val'.")   

    def get_action(self, obs):
        ###################################################
        ########## YOU CAN ONLY CHANGE THIS PART ##########
        """
        1) Pre-process the observation input, which is current 'scan' data.
        2) Get predicted action from the model.
        3) Post-process the action. Be sure to satisfy the limitation of steer and speed values.
        """

        speed = 4
        
        # Pre-processing
        x = np.asarray(obs, dtype=np.float32).ravel()[None, :]
        x = np.nan_to_num(x, nan=0.0, posinf=self.max_obs_value, neginf=0.0)
        x = np.clip(x, 0.0, self.max_obs_value)

        # Downsample the observation
        # D = x.shape[1]  # 720
        idx = np.linspace(0, 719, self.obs_num).round().astype(int)
        x = x[:, idx]
        xn = (x - self.obs_mean) / self.obs_std


        y_hat_n = self.model.predict(xn)
        steer = y_hat_n[0] * self.action_std + self.action_mean


        # manual post-processing
        steer = float(steer[0])
        midpoint = len(x[0])//2
        center = float(np.min(x[0, midpoint-1:midpoint+1]))
        left = float(np.min(x[0, :3]))
        right = float(np.min(x[0, -3:]))
        # left = float(min(x[0, 0], x[0, 1], x[0, 2]))
        # right = float(min(x[0, -1], x[0, -2], x[0, -3]))
        left = float(x[0, 0])
        right = float(x[0, -1])

    
        if center < 0.9:    # For escape when close to wall
            steer = (-1 if left > right else 1) * (0.52 - center * 0.1)

        steer = np.clip(steer, -self.max_steer, self.max_steer)
        speed = np.clip(speed, self.min_speed, self.max_speed)
        action = np.array([[steer, speed]], dtype=np.float32)
        
        ###################################################
        ###################################################
        return action


    ######################################################
    #####           DO NOT CHANGE THIS PART          #####
    ##### THIS IS A PART OF THE TA's EVALUATION CODE #####
    ######################################################
    def query_callback(self, query_msg):
        
        id = query_msg.id
        team = query_msg.team
        map = query_msg.map
        trial = query_msg.trial
        exit = query_msg.exit 
        
        result_msg = Result()
        
        START_TIME = time.time()
            
        try:
            if team != TEAM_NAME:
                return
            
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
            _, _, scan = obs

            step = 0
            terminate = False

            while True:

                act = self.get_action(scan)
                steer = np.clip(act[0][0], -self.max_steer, self.max_steer)
                speed = np.clip(act[0][1], self.min_speed, self.max_speed)
                
                obs, _, terminate, _, info = env.step(np.array([steer, speed]))
                _, _, scan = obs
                step += 1

                current_pose = env.unwrapped.sim.agent_poses[env.unwrapped.ego_idx]
                pose_msg = Pose2D()
                pose_msg.x = float(current_pose[0])
                pose_msg.y = float(current_pose[1])
                pose_msg.theta = float(current_pose[2])
                self.pose_pub.publish(pose_msg)
                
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
            error_message = traceback.format_exc()
            self.get_logger().error(f">>> Script Error - {str(e)}\n{error_message}")
            self.result_pub.publish(result_msg)
        
        if exit:
            rclpy.shutdown()
        return

def main():
    args = get_args()
    rclpy.init()
    node = GaussianProcess(args)
    rclpy.spin(node)


if __name__ == '__main__':
    main()