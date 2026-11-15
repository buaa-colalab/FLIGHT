import re
import time
from unrealcv.api import UnrealCv_API
from unrealcv.launcher import RunUnreal
from unrealcv.util import parse_resolution
import argparse
import json
import copy
import numpy as np
import os
import env_config

class_name = {
    "player": "bp_character_C",
    "animal": "BP_animal_C",
    "drone": "BP_drone01_C",
    "car": "BP_Hatchback_child_base_C", 
    "motorbike": "BP_BaseBike_C",
}

Addition_Vechicles={ 
    "car":["BP_Hatchback_child_extras_C","BP_Hatchback_child_police_C","BP_Hatchback_child_taxi_C",
            "BP_Sedan_child_base_C","BP_Sedan_child_extras_C","BP_Sedan_child_police_C","BP_Sedan_child_taxi_C",
            "BP_SUV_child_base_C","BP_SUV_child_extras_C","BP_SUV_child_police_C","BP_SUV_child_taxi_C"],
    "motorbike":["BP_Custom_Base_C","BP_Custom_Extras_C","BP_Custom_Police_C"
                ,"BP_Enduro_Base_C","BP_Enduro_Extras_C","BP_Enduro_Police_C"
                  ,"BP_Naked_Base_C","BP_Naked_Extras_C","BP_Naked_Police_C"
                  ,"BP_BaseBike_TwoPassengers_C"]
}

player_config = {
        "name": [],
        "cam_id": [],
        "class_name": [],
        "internal_nav": True,
        "scale": [1, 1, 1],
        "relative_location": [20, 0, 0],
        "relative_rotation": [0, 0, 0],
        "head_action_continuous": {
            "high": [15, 15, 15],
            "low":  [-15, -15, -15]
        },
        "head_action": [
            [0, 0, 0], [0, 30, 0], [0, -30, 0]],
        "animation_action": ["stand", "jump", "crouch"],
        "move_action": [
            [0, 100], [0, -100], [15, 50], [-15, 50], [30, 0], [-30, 0], [0, 0]
        ],
        "move_action_continuous": {
            "high": [30, 100],
            "low": [-30, -100]
        }
    }

animal_config = {
        "name": [],
        "cam_id": [],
        "class_name": [],
        "internal_nav": True,
        "scale": [1, 1, 1],
        "relative_location": [20, 0, 0],
        "relative_rotation": [0, 0, 0],
        "move_action": [
            [0, 200],
            [0, -200],
            [15, 100],
            [-15, 100],
            [30, 0],
            [-30, 0],
            [0, 0]
        ],
        "move_action_continuous": {
            "high": [30, 200],
            "low": [-30, -200]
        }
    }

drone_config = {
    "name": [],
    "cam_id": [],
    "class_name": [],
    "internal_nav": False,
    "scale": [0.1, 0.1, 0.1],
    "relative_location": [0, 0, 0],
    "relative_rotation": [0, 0, 0],
    "move_action": [
        [0.5, 0, 0, 0],
        [-0.5, 0, 0, 0],
        [0, 0.5, 0, 0],
        [0, -0.5, 0, 0],
        [0, 0, 0.5, 0],
        [0, 0, -0.5, 0],
        [0, 0, 0, 1],
        [0, 0, 0, -1],
        [0, 0, 0, 0]
    ],
    "move_action_continuous": {
        "high": [1, 1, 1, 1],
        "low": [-1, -1, -1, -1]
    }
    }

car_config = {
    "name": [],
    "cam_id": [],
    "class_name": [],
    "internal_nav": True,
    "scale": [1, 1, 1],
    "relative_location": [0, 0,  0],
    "relative_rotation": [0, 0, 0],
    "move_action": [
        [ 1,  0],
        [ -0.3,  0],
        [ 0.5,  1],
        [ 0.5, -1],
        [ 0,  0]
    ],
    "move_action_continuous": {
        "high": [ 1,  1],
        "low":  [0, -1]
    }
}

motorbike_config = {
    "name": [],
    "cam_id": [],
    "class_name": [],
    "internal_nav": True,
    "scale": [1, 1, 1],
    "relative_location": [0, 0,  0],
    "relative_rotation": [0, 0, 0],
    "move_action": [
        [1,  0],
        [-0.3,  0],
        [0.5,  1],
        [0.5, -1],
        [0,  0]
    ],
    "move_action_continuous": {
        "high": [1,  1],
        "low":  [0, -1]
    }
}


agents = {
    "player": player_config,
    "animal": animal_config,
    "drone": drone_config,
    "car": car_config,
    "motorbike": motorbike_config
}

def process_batch(binary_path, map_list, is_ue4, args):
    if not map_list:
        return

    print(f"\n>>> Starting Binary: {binary_path} ...")
    ue_binary = RunUnreal(ENV_BIN=binary_path, ENV_MAP=map_list[0])
    env_ip, env_port = ue_binary.start(args.use_docker, parse_resolution(args.resolution), args.display, args.use_opengl, args.offscreen, args.nullrhi, str(args.gpu_id))
    unrealcv = UnrealCv_API(env_port, env_ip, parse_resolution(args.resolution), 'tcp')
    
    if not os.path.exists(args.target_dir):
        os.makedirs(args.target_dir)

    for env_map in map_list:
        target_json_path = os.path.join(args.target_dir, f'{env_map}.json')
        
        if os.path.exists(target_json_path):
            print(f'[Skip] {env_map}: JSON already exists.')
            continue

        print(f"[-] Processing map: {env_map}")
        unrealcv.set_map(env_map)
        
        time.sleep(5) 
        
        current_map_name = unrealcv.client.request('vget /level/name')
        
        if not current_map_name or env_map.lower() not in str(current_map_name).lower():
            print(f"    ! Error: Map '{env_map}' not found in this binary (Current: {current_map_name}). Skipping.")
            continue
            
        print(f"    > Map loaded successfully: {current_map_name}")
        
        current_agents = {
            "player": copy.deepcopy(player_config),
            "animal": copy.deepcopy(animal_config),
            "drone": copy.deepcopy(drone_config),
            "car": copy.deepcopy(car_config),
            "motorbike": copy.deepcopy(motorbike_config)
        }

        env_config_dict = {
            "env_name": env_map,
            "env_bin": binary_path,
            "env_map": env_map,
            "env_bin_win": binary_path,
            "env_bin_mac": binary_path,
            "third_cam": {
                "cam_id": 0,
                "pitch": -90,
                "yaw": 0,
                "roll": 0,
                "height_top_view": 1500,
                "fov": 90
            },
            "height": 500,
            "interval": 1000,
            "agents": current_agents,
            "safe_start": [],
            "reset_area": [0, 0, 0, 0, 0, 0],
            "random_init": False,
            "env": {
                "interactive_door": [],
                "Extra_Vehicles": Addition_Vechicles,
                "Pickable_object": {
                    "class_name": "BP_GrabMoveDrop_C",
                }
            }
        }

        cam_num = unrealcv.get_camera_num()
        start_pos_list = []
        cam_locs = []
        for i in range(cam_num):
            if i not in unrealcv.cam:
                unrealcv.cam[i] = {}
            loc = unrealcv.get_cam_location(i)
            cam_locs.append(loc)
        
        objects = unrealcv.get_objects()

        print(f"    > Object number: {len(objects)}")
        env_config_dict['obj_num'] = len(objects)
        for obj in objects:
            if 'RecastNavMesh' in obj:
                uclass = unrealcv.get_obj_uclass(obj)
                bbox = unrealcv.get_obj_size(obj)
                bbox[0] = bbox[0]/100.0
                bbox[1] = bbox[1]/100.0
                bbox[2] = bbox[2]/100.0
                size = bbox[0] * bbox[1] * bbox[2]
                area = bbox[0] * bbox[1]
                env_config_dict['size'] = size
                env_config_dict['area'] = area
                env_config_dict['bbox'] = bbox

        def generate_nav_goal(player, radius):
            cmd = f'vbp {player} generate_nav_goal {radius}'
            res = unrealcv.client.request(cmd)
            goal = unrealcv.decoder.string2vector(res)
            if len(goal) == 0:
                print(f'    ! Failed to generate nav goal for {player}')
                return None
            return goal

        def match_cam_id(cam_locs, obj_name):
            obj_loc = unrealcv.get_obj_location(obj_name)
            dis_list = []
            for loc in cam_locs:
                distance = unrealcv.get_distance(loc, obj_loc, 3)
                dis_list.append(distance)
            if not dis_list: return 0
            cam_id = dis_list.index(min(dis_list))
            return cam_id

        for obj in objects:
            if re.match(re.compile(r'bp_character', re.I), obj) is not None:
                current_agents['player']['name'].append(obj)
                current_agents['player']['class_name'].append(class_name['player'])
                current_agents['player']['cam_id'].append(match_cam_id(cam_locs, obj))
                start_pos_list.append(unrealcv.get_obj_location(obj))
                for i in range(10):
                    goal_loc = generate_nav_goal(obj, 2000)
                    if goal_loc is not None:
                        goal_loc[-1] += 50
                        start_pos_list.append(goal_loc)
            elif re.match(re.compile(r'bp_animal', re.I), obj) is not None:
                current_agents['animal']['name'].append(obj)
                current_agents['animal']['class_name'].append(class_name['animal'])
                current_agents['animal']['cam_id'].append(match_cam_id(cam_locs, obj))
                start_pos_list.append(unrealcv.get_obj_location(obj))
            elif re.match(re.compile(r'bp_drone', re.I), obj) is not None:
                current_agents['drone']['name'].append(obj)
                current_agents['drone']['cam_id'].append(match_cam_id(cam_locs, obj))
                current_agents['drone']['class_name'].append(class_name['drone'])
                if not is_ue4: 
                    current_agents['drone']['relative_location'] = [0, 0, 20]
                    current_agents['drone']['relative_rotation'] = [0, 0, 90]
            elif re.match(re.compile(r'bp_basecar|BP_Hatchback', re.I), obj) is not None:
                current_agents['car']['name'].append(obj)
                current_agents['car']['cam_id'].append(match_cam_id(cam_locs, obj))
                current_agents['car']['class_name'].append(class_name['car'])
                start_pos_list.append(unrealcv.get_obj_location(obj))
            elif re.match(re.compile(r'sport|motorbike|BP_BaseBike', re.I), obj) is not None:
                current_agents['motorbike']['name'].append(obj)
                current_agents['motorbike']['cam_id'].append(match_cam_id(cam_locs, obj))
                current_agents['motorbike']['class_name'].append(class_name['motorbike'])
                start_pos_list.append(unrealcv.get_obj_location(obj))
            elif re.match(re.compile(r'bp_door', re.I), obj) is not None or re.match(re.compile(r'animateddoor', re.I), obj) is not None:
                env_config_dict['env']['interactive_door'].append(obj)

        current_agents = {k: v for k, v in current_agents.items() if len(v['name']) > 0} 
        env_config_dict['agents'] = current_agents

        env_config_dict['safe_start'] = start_pos_list
        if start_pos_list:
            cam_x = [cam_loc[0] for cam_loc in start_pos_list]
            cam_y = [cam_loc[1] for cam_loc in start_pos_list]
            cam_z = [cam_loc[2] for cam_loc in start_pos_list]
            env_config_dict['height'] = max(cam_z)
            env_config_dict['reset_area'] = [min(cam_x), max(cam_x), min(cam_y), max(cam_y), min(cam_z), max(cam_z)]
            env_config_dict['third_cam']['height_top_view'] = env_config_dict['height'] + 1000

        with open(target_json_path, 'w') as json_file:
            json.dump(env_config_dict, json_file, indent=4)
            print(f"    > Saved JSON: {target_json_path}")

    unrealcv.client.disconnect()
    ue_binary.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--env-map', default='ModularBuilding', help='The map to load')
    parser.add_argument('--target_dir', default='gym_unrealcv/envs/setting/Track', help='The folder to save the json file')
    parser.add_argument('--use-docker', action='store_true', help='Run the game in a docker container')
    parser.add_argument('--resolution', '-res', default='640x480', help='The resolution in the unrealcv.ini file')
    parser.add_argument('--display', default=None, help='The display to use')
    parser.add_argument('--use-opengl', action='store_true', help='Use OpenGL for rendering')
    parser.add_argument('--offscreen', action='store_true', help='Use offscreen rendering')
    parser.add_argument('--nullrhi', action='store_true', help='Use the NullRHI')
    parser.add_argument('--show', action='store_true', help='show the get image result')
    parser.add_argument('--gpu-id', default=None, help='The GPU to use')
    parser.add_argument('--ue4-bin', default="C:\\UnrealEnv\\Collection_WinNoEditor_0424_25\\Collection\\Binaries\\Win64\\Collection.exe", help='Path to the UE4 binary')
    parser.add_argument('--ue5-bin', default="C:\\UnrealZoo_UE5_5_Win64_v1.0.4\\UnrealZoo_UE5_5\\Binaries\\Win64\\UnrealZoo_UE5_5.exe", help='Path to the UE5 binary')
    args = parser.parse_args()

    if args.env_map == 'all':
        print("======== Processing UE4 maps (from env_config.UE4_Sence) ========")
        process_batch(args.ue4_bin, env_config.UE4_Sence, True, args)

        print("\n======== Processing UE5 maps (from env_config.UE5_Sence) ========")
        process_batch(args.ue5_bin, env_config.UE5_Sence, False, args)
    else:
        # Support a comma-separated list of maps, routed to the right binary.
        requested_maps = [m.strip() for m in args.env_map.split(',') if m.strip()]
        ue4_maps = [m for m in requested_maps if m in env_config.UE4_Sence]
        ue5_maps = [m for m in requested_maps if m in env_config.UE5_Sence]
        unknown_maps = [m for m in requested_maps if m not in env_config.UE4_Sence and m not in env_config.UE5_Sence]

        if unknown_maps:
            print(f'Invalid environment map(s): {", ".join(unknown_maps)}, not found in env_config.UE4_Sence or env_config.UE5_Sence')
            exit()

        if ue4_maps:
            process_batch(args.ue4_bin, ue4_maps, True, args)
        if ue5_maps:
            process_batch(args.ue5_bin, ue5_maps, False, args)