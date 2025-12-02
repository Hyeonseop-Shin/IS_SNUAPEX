# MIT License

# Copyright (c) 2020 Joseph Auckley, Matthew O'Kelly, Aman Sinha, Hongrui Zheng

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""
Generates random tracks.
Adapted from https://gym.openai.com/envs/CarRacing-v0
Author: Hongrui Zheng

Note: additional requirements
    - shapely
    - opencv-python
"""
import os
import math
import pathlib

import cv2
import matplotlib.pyplot as plt
import numpy as np
import shapely.geometry as shp


def main(args):
    outdir = os.path.dirname(os.path.abspath(__file__)) / args.outdir / args.name
    seed = args.seed

    np.random.seed(seed)

    outdir.mkdir(parents=True, exist_ok=True)

    checkpoints = None
    if os.path.isfile(args.checkpoints):
        import csv
        with open(args.checkpoints, 'r') as f:
            checkpoints = list(csv.reader(f))

    while True:
        try:
            print(f"[info] creating track {args.name}")
            track, track_int, track_ext = create_track(checkpoints)
            
            # Generate obstacles along the track
            print(f"[info] generating {args.num_obstacles} obstacles")
            obstacles = generate_obstacles(track, track_int, track_ext, args.num_obstacles, seed)
            
            # Adjust waypoints to avoid obstacles
            print(f"[info] adjusting waypoints to avoid obstacles")
            track_adjusted = adjust_waypoints_for_obstacles(track, track_int, track_ext, obstacles)
            
            # Convert and save track with obstacles
            convert_track(track_adjusted, track_int, track_ext, args.name, outdir, obstacles)
            print(f"[info] saved track {args.name} with {len(obstacles)} obstacles in {outdir}/")
            break
        except Exception as e:  # noqa: F841
            print(f"[error] failed to create track: {e}. Retrying...")
            continue


def create_track(checkpoints=None):

    ###################################################
    ########## YOU CAN ONLY CHANGE THIS PART  #########
    CHECKPOINTS = 16
    SCALE = 6.0
    TRACK_RAD = 900 / SCALE
    TRACK_DETAIL_STEP = 21 / SCALE
    TRACK_TURN_RATE = 0.5
    WIDTH = 6.0         # lanewidth
    ###################################################
    ###################################################

    start_alpha = 0.0

    # Create checkpoints
    '''
        alpha : random angle between 2pi * i ~ 2pi * (i+1)
        x, y : cos / sin position of alpha and radius which was randomly chosen
    '''
    if checkpoints is None:
        checkpoints = []
        for c in range(CHECKPOINTS):
            alpha = 2 * math.pi * c / CHECKPOINTS + np.random.uniform(
                0, 2 * math.pi * 1 / CHECKPOINTS
            )
            rad = np.random.uniform(TRACK_RAD / 3, TRACK_RAD)
            if c == 0:
                alpha = 0
                rad = 1.5 * TRACK_RAD
            if c == CHECKPOINTS - 1:
                alpha = 2 * math.pi * c / CHECKPOINTS
                start_alpha = 2 * math.pi * (-0.5) / CHECKPOINTS
                rad = 1.5 * TRACK_RAD
            checkpoints.append((alpha, rad * math.cos(alpha), rad * math.sin(alpha)))

    else:
        # add radian angles
        for i, checkpoint in enumerate(checkpoints):
            cos, sin = float(checkpoint[0])/1.5, float(checkpoint[1])/1.5
            alpha = (np.angle(cos + 1j*sin) + 2*np.pi) % (2*np.pi)
            checkpoints[i] = [alpha, cos, sin]
        start_alpha = 2 * math.pi * (-0.5) / len(checkpoints)

    # Go from one checkpoint to another to create track
    x, y, beta = checkpoints[0][1], 0, 0
    dest_i = 0
    laps = 0
    track = []
    no_freeze = 2500
    visited_other_side = False
    while True:
        alpha = math.atan2(y, x)
        if visited_other_side and alpha > 0:
            laps += 1
            visited_other_side = False
        if alpha < 0:
            visited_other_side = True
            alpha += 2 * math.pi
        while True:
            failed = True
            while True:
                dest_alpha, dest_x, dest_y = checkpoints[dest_i % len(checkpoints)]
                if alpha <= dest_alpha:
                    failed = False
                    break
                dest_i += 1
                if dest_i % len(checkpoints) == 0:
                    break
            if not failed:
                break
            alpha -= 2 * math.pi
            continue
        r1x = math.cos(beta)
        r1y = math.sin(beta)
        p1x = -r1y
        p1y = r1x
        dest_dx = dest_x - x
        dest_dy = dest_y - y
        proj = r1x * dest_dx + r1y * dest_dy
        while beta - alpha > 1.5 * math.pi:
            beta -= 2 * math.pi
        while beta - alpha < -1.5 * math.pi:
            beta += 2 * math.pi
        prev_beta = beta
        proj *= SCALE
        if proj > 0.3:
            beta -= min(TRACK_TURN_RATE, abs(0.001 * proj))
        if proj < -0.3:
            beta += min(TRACK_TURN_RATE, abs(0.001 * proj))
        x += p1x * TRACK_DETAIL_STEP
        y += p1y * TRACK_DETAIL_STEP
        track.append((alpha, prev_beta * 0.5 + beta * 0.5, x, y))
        if laps > 4:
            break
        no_freeze -= 1
        if no_freeze == 0:
            break

    # Find closed loop
    i1, i2 = -1, -1
    i = len(track)
    while True:
        i -= 1
        if i == 0:
            return False
        pass_through_start = (
            track[i][0] > start_alpha and track[i - 1][0] <= start_alpha
        )
        if pass_through_start and i2 == -1:
            i2 = i
        elif pass_through_start and i1 == -1:
            i1 = i
            break

    print("[info] track generation: %i..%i -> %i-tiles track" % (i1, i2, i2 - i1))

    assert i1 != -1
    assert i2 != -1

    track = track[i1 : i2 - 1]
    first_beta = track[0][1]
    first_perp_x = math.cos(first_beta)
    first_perp_y = math.sin(first_beta)

    # Length of perpendicular jump to put together head and tail
    well_glued_together = np.sqrt(
        np.square(first_perp_x * (track[0][2] - track[-1][2]))
        + np.square(first_perp_y * (track[0][3] - track[-1][3]))
    )
    if well_glued_together > TRACK_DETAIL_STEP:
        return False

    # Converting to numpy array
    track_xy = [(x, y) for (a1, b1, x, y) in track]
    track_xy = np.asarray(track_xy)
    track_poly = shp.Polygon(track_xy)

    # Finding interior and exterior walls
    track_xy_offset_in = track_poly.buffer(WIDTH)
    track_xy_offset_out = track_poly.buffer(-WIDTH)
    track_xy_offset_in_np = np.array(track_xy_offset_in.exterior.xy).T
    track_xy_offset_out_np = np.array(track_xy_offset_out.exterior.xy).T

    return track_xy, track_xy_offset_in_np, track_xy_offset_out_np


def generate_obstacles(track, track_int, track_ext, num_obstacles, seed):
    """
    Generate obstacles along the track similar to rccar_env.py
    
    Args:
        track: centerline waypoints (N, 2)
        track_int: interior boundary (M, 2)
        track_ext: exterior boundary (K, 2)
        num_obstacles: number of obstacle pairs to generate
        seed: random seed for reproducibility
    
    Returns:
        List of obstacle dictionaries with 'x', 'y', 'theta' keys
    """
    if num_obstacles == 0:
        return []
    
    np.random.seed(seed + 1)  # Different seed for obstacles
    
    center_xs = track[:, 0]
    center_ys = track[:, 1]
    
    # Calculate track direction at each point
    dx = np.diff(center_xs, append=center_xs[0])
    dy = np.diff(center_ys, append=center_ys[0])
    thetas = np.arctan2(dy, dx)
    
    # Estimate track width from boundaries
    # Use average distance from center to boundaries
    track_width = 6.0  # Default from create_track WIDTH parameter
    offset_dist = track_width * 0.5 * 0.8  # 80% of half-width
    
    # Calculate left and right boundaries from centerline
    right_xs = center_xs - offset_dist * np.sin(thetas)
    right_ys = center_ys + offset_dist * np.cos(thetas)
    
    left_xs = center_xs + offset_dist * np.sin(thetas)
    left_ys = center_ys - offset_dist * np.cos(thetas)
    
    # Select random positions along track (similar to rccar_env.py)
    n_interval = 20  # Sample every n_interval indices
    grouped_index = np.array([i for i in range(0, len(center_xs), n_interval)])
    
    if len(grouped_index) < num_obstacles:
        print(f"[warning] track too short for {num_obstacles} obstacles, using {len(grouped_index)}")
        num_obstacles = len(grouped_index)
    
    indices = np.sort(np.random.choice(a=len(grouped_index), size=num_obstacles, replace=False))
    indices = grouped_index[indices]
    np.random.shuffle(indices)
    
    # Generate obstacle positions (create pairs like rccar_env.py)
    alphas = np.random.uniform(0, 1, size=num_obstacles)
    alphas_half_mask = alphas > 0.5
    alphas = alphas_half_mask * 0.45 + alphas * 0.55
    alphas_twin = alphas + (1 - 2 * alphas_half_mask) * 0.1
    
    l_xs = left_xs[indices]
    r_xs = right_xs[indices]
    l_ys = left_ys[indices]
    r_ys = right_ys[indices]
    ths = thetas[indices]
    
    # First obstacle in each pair
    final_xs = (1 - alphas) * l_xs + alphas * r_xs
    final_ys = (1 - alphas) * l_ys + alphas * r_ys
    
    # Twin obstacle in each pair
    final_xs_twin = (1 - alphas_twin) * l_xs + alphas_twin * r_xs
    final_ys_twin = (1 - alphas_twin) * l_ys + alphas_twin * r_ys
    
    # Combine into obstacle list
    obstacles = []
    for i in range(num_obstacles):
        obstacles.append({'x': final_xs[i], 'y': final_ys[i], 'theta': ths[i]})
        obstacles.append({'x': final_xs_twin[i], 'y': final_ys_twin[i], 'theta': ths[i]})
    
    print(f"[info] generated {len(obstacles)} obstacle positions (pairs)")
    return obstacles


def adjust_waypoints_for_obstacles(track, track_int, track_ext, obstacles, 
                                   obstacle_radius=0.3, influence_distance=3.0):
    """
    Adjust waypoints to avoid obstacles by shifting toward the side with more space.
    
    Args:
        track: original centerline waypoints (N, 2)
        track_int: interior boundary (M, 2)
        track_ext: exterior boundary (K, 2)
        obstacles: list of obstacle dicts with 'x', 'y', 'theta'
        obstacle_radius: radius of each obstacle (meters)
        influence_distance: distance within which obstacles affect waypoints (meters)
    
    Returns:
        Adjusted track waypoints (N, 2)
    """
    if len(obstacles) == 0:
        return track
    
    track_adjusted = track.copy()
    
    # Convert obstacles to numpy array for vectorized operations
    obs_positions = np.array([[obs['x'], obs['y']] for obs in obstacles])
    
    for i, waypoint in enumerate(track):
        # Calculate distances to all obstacles
        distances = np.linalg.norm(obs_positions - waypoint, axis=1)
        
        # Find obstacles within influence distance
        nearby_mask = distances < influence_distance
        
        if not np.any(nearby_mask):
            continue  # No nearby obstacles, keep original waypoint
        
        nearby_obstacles = obs_positions[nearby_mask]
        nearby_distances = distances[nearby_mask]
        
        # Calculate track direction at this waypoint
        if i < len(track) - 1:
            track_dir = track[i + 1] - waypoint
        else:
            track_dir = waypoint - track[i - 1]
        
        track_dir = track_dir / (np.linalg.norm(track_dir) + 1e-6)
        
        # Calculate perpendicular direction (left side of track)
        perp_dir = np.array([-track_dir[1], track_dir[0]])
        
        # Find distances to left and right walls
        # Distance to interior boundary (one side)
        dist_to_int = np.min(np.linalg.norm(track_int - waypoint, axis=1))
        # Distance to exterior boundary (other side)
        dist_to_ext = np.min(np.linalg.norm(track_ext - waypoint, axis=1))
        
        # Determine which side has obstacles and which has more space
        # Project obstacles onto perpendicular direction
        for obs_pos, obs_dist in zip(nearby_obstacles, nearby_distances):
            obs_vec = obs_pos - waypoint
            side = np.dot(obs_vec, perp_dir)  # Positive = left, negative = right
            
            # Calculate avoidance adjustment
            # Weight decreases with distance
            weight = max(0, 1.0 - obs_dist / influence_distance)
            
            # Move away from obstacle (opposite direction)
            # Scale by obstacle proximity and available space
            if side > 0:  # Obstacle on left, move right
                shift_amount = -weight * 0.5  # Negative = move right
            else:  # Obstacle on right, move left
                shift_amount = weight * 0.5  # Positive = move left
            
            # Apply shift perpendicular to track direction
            shift_vector = perp_dir * shift_amount
            
            # Ensure we don't move too close to walls
            new_waypoint = waypoint + shift_vector
            
            # Check if new waypoint is still within track bounds
            new_dist_int = np.min(np.linalg.norm(track_int - new_waypoint, axis=1))
            new_dist_ext = np.min(np.linalg.norm(track_ext - new_waypoint, axis=1))
            
            # Only apply shift if it keeps us within safe bounds
            if new_dist_int > 0.5 and new_dist_ext > 0.5:
                track_adjusted[i] = new_waypoint
                waypoint = new_waypoint  # Update for next obstacle
    
    return track_adjusted


def convert_track(track, track_int, track_ext, track_name, outdir, obstacles=None):
    # converts track to image and saves the centerline as waypoints
    fig, ax = plt.subplots()
    fig.set_size_inches(20, 20)
    ax.plot(track_int[:, 0], track_int[:, 1], color="black", linewidth=3)
    ax.plot(track_ext[:, 0], track_ext[:, 1], color="black", linewidth=3)
    
    # Draw obstacles if they exist (for visualization)
    if obstacles is not None and len(obstacles) > 0:
        for obs in obstacles:
            # Draw obstacle as a small circle
            circle = plt.Circle((obs['x'], obs['y']), 0.3, color='red', fill=True, alpha=0.7)
            ax.add_patch(circle)
        print(f"[info] drawn {len(obstacles)} obstacles on map")
    
    plt.tight_layout()
    ax.set_aspect("equal")
    ax.set_xlim(-180, 300)
    ax.set_ylim(-300, 300)
    plt.axis("off")

    track_filepath = outdir / f"{track_name}_map.png"
    plt.savefig(track_filepath, dpi=80)
    plt.close()

    map_width, map_height = fig.canvas.get_width_height()
    print("[info] map image size: ", map_width, map_height)

    # Transform the track center line into pixel coordinates
    xy_pixels = ax.transData.transform(track)
    origin_x_pix = xy_pixels[0, 0]
    origin_y_pix = xy_pixels[0, 1]

    xy_pixels = xy_pixels - np.array([[origin_x_pix, origin_y_pix]])

    map_origin_x = -origin_x_pix * 0.05
    map_origin_y = -origin_y_pix * 0.05

    # Convert image using cv2
    cv_img = cv2.imread(str(track_filepath), -1)
    cv_img_bw = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    # Save image
    cv2.imwrite(str(track_filepath), cv_img_bw)
    cv2.imwrite(str(track_filepath.with_suffix(".pgm")), cv_img_bw)

    # create yaml file
    with open(track_filepath.with_suffix(".yaml"), "w") as yaml:
        yaml.write(f"image: {track_name}_map.pgm\n")
        yaml.write("resolution: 0.062500\n")
        yaml.write(f"origin: [{map_origin_x},{map_origin_y},0.000000]\n")
        yaml.write("negate: 0\n")
        yaml.write("occupied_thresh: 0.45\n")
        yaml.write("free_thresh: 0.196\n")
        yaml.write("width: 2.5\n")        # just for code completion

    # Saving centerline as a csv
    centerline_filepath = outdir / f"{track_name}_centerline.csv"
    with open(centerline_filepath, "w") as waypoints_csv:
        waypoints_csv.write("#x,y\n")
        for i, row in enumerate(xy_pixels):
            waypoints_csv.write(f"{0.05 * row[0]}, {0.05 * row[1]}\n")
    
    # Save obstacles if they exist
    if obstacles is not None and len(obstacles) > 0:
        obstacles_filepath = outdir / f"{track_name}_obstacles.csv"
        with open(obstacles_filepath, "w") as obstacles_csv:
            obstacles_csv.write("#x,y,theta\n")
            for obs in obstacles:
                obstacles_csv.write(f"{obs['x']},{obs['y']},{obs['theta']}\n")
        print(f"[info] saved {len(obstacles)} obstacles to {obstacles_filepath}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seed", type=int, default=123, help="The seed for the numpy."
    )
    parser.add_argument(
        "--outdir", type=pathlib.Path, default="../maps", help="Out directory."
    )
    parser.add_argument(
        "--name", type=str, default="map0", help="Name of map."
    )
    parser.add_argument(
        "--checkpoints", type=pathlib.Path, default='./', help="Checkpoints directory."
    )
    parser.add_argument(
        "--num_obstacles", type=int, default=10, help="Number of obstacle pairs to generate."
    )
    args = parser.parse_args()

    main(args)
