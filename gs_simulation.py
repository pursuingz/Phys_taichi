import sys

sys.path.append("gaussian-splatting")

import argparse
import math
import cv2
import torch
import os
import numpy as np
import json

import taichi as ti

from tqdm import tqdm, trange
from mpm_engine.mpm_solver import MPMSolver

# Gaussian splatting dependencies
from utils.sh_utils import eval_sh
from scene.gaussian_model import GaussianModel
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from scene.cameras import Camera as GSCamera
from gaussian_renderer import render, GaussianModel
from utils.system_utils import searchForMaxIteration
from utils.graphics_utils import focal2fov

# MPM dependencies
from mpm_solver_warp.engine_utils import *
from mpm_solver_warp.mpm_solver_warp import MPM_Simulator_WARP
import warp as wp

# Particle filling dependencies
from particle_filling.filling import *

# Utils
from utils.decode_param import *
from utils.transformation_utils import *
from utils.camera_view_utils import *
from utils.render_utils import *

wp.init()
wp.config.verify_cuda = True

ti.init(arch=ti.cuda, device_memory_GB=8.0)


class PipelineParamsNoparse:
    """Same as PipelineParams but without argument parser."""

    def __init__(self):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False


def load_checkpoint(model_path, sh_degree=3, iteration=-1):
    # Find checkpoint
    checkpt_dir = os.path.join(model_path, "point_cloud")
    checkpt_path = os.path.join(
        checkpt_dir, "point_cloud.ply"
    )

    # Load guassians
    gaussians = GaussianModel(sh_degree)
    gaussians.load_ply(checkpt_path)
    return gaussians


if __name__ == "__main__":
    print("Loading scene...")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_ply", action="store_true")
    parser.add_argument("--output_h5", action="store_true")
    parser.add_argument("--render_img", action="store_true")
    parser.add_argument("--compile_video", action="store_true")
    parser.add_argument("--white_bg", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        AssertionError("Model path does not exist!")
    if not os.path.exists(args.config):
        AssertionError("Scene config does not exist!")
    if args.output_path is not None and not os.path.exists(args.output_path):
        os.makedirs(args.output_path)

    # load scene config
    print("Loading scene config...")
    (
        material_params,
        bc_params,
        time_params,
        preprocessing_params,
        camera_params,
    ) = decode_param_json(args.config)

    # load gaussians
    print("Loading gaussians...")
    model_path = args.model_path
    gaussians = load_checkpoint(model_path)
    pipeline = PipelineParamsNoparse()
    pipeline.compute_cov3D_python = True
    background = (
        torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
        if args.white_bg
        else torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    )

    # init the scene
    print("Initializing scene and pre-processing...")
    params = load_params_from_gs(gaussians, pipeline)

    init_pos = params["pos"]
    init_cov = params["cov3D_precomp"]
    init_screen_points = params["screen_points"]
    init_opacity = params["opacity"]
    init_shs = params["shs"]
    init_target = params["label"]

    # throw away low opacity kernels
    '''
    mask_1 = init_opacity[:, 0] > preprocessing_params["opacity_threshold"]
    init_pos = init_pos[mask_1, :]
    init_cov = init_cov[mask_1, :]
    init_opacity = init_opacity[mask_1, :]
    init_screen_points = init_screen_points[mask_1, :]
    init_shs = init_shs[mask_1, :]
    init_target = init_target[mask_1, :]
    '''
    # rorate and translate object
    if args.debug:
        if not os.path.exists("./log"):
            os.makedirs("./log")
        particle_position_tensor_to_ply(
            init_pos,
            "./log/init_particles.ply",
        )
    rotation_matrices = generate_rotation_matrices(
        torch.tensor(preprocessing_params["rotation_degree"]),
        preprocessing_params["rotation_axis"],
    )
    rotated_pos = apply_rotations(init_pos, rotation_matrices)

    if args.debug:
        particle_position_tensor_to_ply(rotated_pos, "./log/rotated_particles.ply")

    # select a sim area and save params of unslected particles
    unselected_pos, unselected_cov, unselected_opacity, unselected_shs = (
        None,
        None,
        None,
        None,
    )
    '''
    mask_1 = init_target[:, 0] == 66
    mask_2 = init_target[:, 0] == 33

    mask = torch.logical_or(mask_1, mask_2) 
    
    unselected_pos = init_pos[~mask, :]
    unselected_cov = init_cov[~mask, :]
    unselected_opacity = init_opacity[~mask, :]
    unselected_shs = init_shs[~mask, :]

    rotated_pos = rotated_pos[mask, :]
    init_cov = init_cov[mask, :]
    init_opacity = init_opacity[mask, :]
    init_shs = init_shs[mask, :]
    target_values = torch.zeros(rotated_pos.shape[0], dtype=torch.int32)
    target_values[mask_1[mask]] = 1
    target_values[mask_2[mask]] = 3
    print("target_values:", target_values)
    rigid_flag = torch.zeros(rotated_pos.shape[0], dtype=torch.int32)
    rigid_flag[mask_1[mask]] = 0
    rigid_flag[mask_2[mask]] = 1
    print("rigid_flag:", rigid_flag)
    '''
    mask_1 = init_target[:, 0] == 5
    mask_2 = init_target[:, 0] == 7

    mask = torch.logical_or(mask_1, mask_2) 

    unselected_pos = init_pos[~mask, :]
    unselected_cov = init_cov[~mask, :]
    unselected_opacity = init_opacity[~mask, :]
    unselected_shs = init_shs[~mask, :]

    rotated_pos = rotated_pos[mask, :]
    init_cov = init_cov[mask, :]
    init_opacity = init_opacity[mask, :]
    init_shs = init_shs[mask, :]
    target_values = torch.zeros(rotated_pos.shape[0], dtype=torch.int32)
    target_values[mask_1[mask]] = 3
    target_values[mask_2[mask]] = 1
    print("target_values:", target_values)
    rigid_flag = torch.zeros(rotated_pos.shape[0], dtype=torch.int32)
    rigid_flag[mask_1[mask]] = 0
    rigid_flag[mask_2[mask]] = 1
    print("rigid_flag:", rigid_flag)

    #########################################################################################
    GROUND_Y = 0.75
    youngs_modulus_scale = 5.5
    poisson_ratio = 0.24
    ti.init(arch=ti.cuda, device_memory_GB=8.0)    
    mpm = MPMSolver(res=(64, 64, 64), size=1, max_num_particles=2 ** 21,
                    E_scale=youngs_modulus_scale, poisson_ratio=poisson_ratio, unbounded=True)    
    

    transformed_pos, scale_origin, original_mean_pos = transform2origin(rotated_pos)
    transformed_pos = shift2center111(transformed_pos)
    transformed_pos = transformed_pos.detach().cpu().numpy()
    target_values = target_values.detach().cpu().numpy()
    rigid_flag = rigid_flag.detach().cpu().numpy()
    print("transformed_pos1 shape:", transformed_pos.shape)
    print("transformed_pos1:", transformed_pos)
    print(1)
    '''
    mpm.add_particles(particles=transformed_pos,
                material=1,
                velocity=(0, 1, 0),
                motion_override_flag_arr=rigid_flag)
    '''
    mpm.add_particles(particles=transformed_pos,
                material=target_values,
                velocity=(0, 1, 0),
                motion_override_flag_arr=None)

    print(2)

    
    mpm.add_surface_collider(point=(0.0, GROUND_Y, 0.0),
                                normal=(0, 1, 0),
                                surface=mpm.surface_separate)
    
    mpm.set_gravity((0, -10, 0)) 

    particles_trajectory = []
    real_gaussian_particle_size = init_pos.shape[0]

    mpm_space_viewpoint_center = (
        torch.tensor(camera_params["mpm_space_viewpoint_center"]).reshape((1, 3)).cuda()
    )
    mpm_space_vertical_upward_axis = (
        torch.tensor(camera_params["mpm_space_vertical_upward_axis"])
        .reshape((1, 3))
        .cuda()
    )
    (
        viewpoint_center_worldspace,
        observant_coordinates,
    ) = get_center_view_worldspace_and_observant_coordinate(
        mpm_space_viewpoint_center,
        mpm_space_vertical_upward_axis,
        rotation_matrices,
        scale_origin,
        original_mean_pos,
    )


    for frame in trange(100):
        particles_info = mpm.particle_info()
        real_gaussian_pos = particles_info['position'][:real_gaussian_particle_size]
        print("real_gaussian_pos shape:", real_gaussian_pos.shape)
        particles_trajectory.append(real_gaussian_pos.copy())
        #print("particles_trajectory shape:", particles_trajectory.shape)
        
        override_velocity = [0, 0, 0]
        cycle_idx = frame // 10
        if cycle_idx % 2 == 0:
            override_velocity = [0, 0.3, 0]
        else:
            override_velocity = [0, -0.3, 0]
        mpm.step(4e-3, override_velocity=override_velocity)
        particles_trajectory_tn3 = np.stack(particles_trajectory)
        real_gaussian_pos = np.stack(real_gaussian_pos)
        
        

        
        real_gaussian_pos = torch.tensor(real_gaussian_pos, device="cuda")
        real_gaussian_pos = undo_all_transforms(
            real_gaussian_pos, rotation_matrices, scale_origin, original_mean_pos
        )
        if args.render_img:
            height = None
            width = None
            current_camera = get_camera_view(
                model_path,
                default_camera_index=camera_params["default_camera_index"],
                center_view_world_space=viewpoint_center_worldspace,
                observant_coordinates=observant_coordinates,
                show_hint=camera_params["show_hint"],
                init_azimuthm=camera_params["init_azimuthm"],
                init_elevation=camera_params["init_elevation"],
                init_radius=camera_params["init_radius"],
                move_camera=camera_params["move_camera"],
                current_frame=frame,
                delta_a=camera_params["delta_a"],
                delta_e=camera_params["delta_e"],
                delta_r=camera_params["delta_r"],
            )
            rasterize = initialize_resterize(
                current_camera, gaussians, pipeline, background
            )
            #init_cov = init_cov / (scale_origin1 * scale_origin1)
            #init_cov = apply_inverse_cov_rotations(init_cov, rotation_matrices)
            
            '''
            pos = torch.cat([real_gaussian_pos, unselected_pos], dim=0)
            cov3D = torch.cat([init_cov, unselected_cov], dim=0)
            opacity = torch.cat([init_opacity, unselected_opacity], dim=0)
            shs = torch.cat([init_shs, unselected_shs], dim=0)
            '''
            pos =real_gaussian_pos
            cov3D = init_cov
            opacity = init_opacity
            shs = init_shs
            
            

            
            colors_precomp = convert_SH(shs, current_camera, gaussians, pos, None)
            rendering, raddi = rasterize(
                means3D=pos,
                means2D=init_screen_points,
                shs=None,
                colors_precomp=colors_precomp,
                opacities=opacity,
                scales=None,
                rotations=None,
                cov3D_precomp=cov3D,
            )
            cv2_img = rendering.permute(1, 2, 0).detach().cpu().numpy()
            cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
            if height is None or width is None:
                height = cv2_img.shape[0] // 2 * 2
                width = cv2_img.shape[1] // 2 * 2
            assert args.output_path is not None
            cv2.imwrite(
                os.path.join(args.output_path, f"{frame}.png".rjust(8, "0")),
                255 * cv2_img,
            )
            del particles_info, real_gaussian_pos, pos, cov3D, opacity, shs
            del colors_precomp, rendering, raddi
            torch.cuda.empty_cache()
    if args.render_img and args.compile_video:
        fps = int(1.0 / time_params["frame_dt"])
        os.system(
            f"ffmpeg -framerate {fps} -i {args.output_path}/%04d.png -c:v libx264 -s {width}x{height} -y -pix_fmt yuv420p {args.output_path}/output.mp4"
        )

