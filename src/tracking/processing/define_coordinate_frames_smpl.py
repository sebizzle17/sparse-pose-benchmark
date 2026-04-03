import os
import time

import numpy as np
import smplx
import torch

from pathlib import Path
from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.arrows import Arrows
from aitviewer.renderables.point_clouds import PointClouds
from aitviewer.renderables.rigid_bodies import RigidBodies
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer
from pyrr.vector import length
import plotly.graph_objects as go
from smplx import SMPL, SMPLH, SMPLX, MANO
from config import paths, settings

from config.config import vertex_set
from modules.utils import transform_smpl_z_up_to_y_up

# Update configuration if necessary (set device/model paths, etc.)
C.update_conf({"smplx_models": paths.smpl_pkl_file, "device": "cpu","z_up": False,"auto_set_floor":False})

colors = {
    "blue": (0.0, 0.0, 1.0, 1.0),
    "red": (1.0, 0.0, 0.0, 1.0),
    "green": (0.0, 1.0, 0.0, 1.0),
}



def plot_vertices_with_id(vertices):
    if len(vertices.shape) == 3:
        vertices = vertices[0]

    # Convert to numpy if it's a tensor
    if isinstance(vertices, torch.Tensor):
        vertices = vertices.detach().cpu().numpy()

    vertices_np = vertices  # Store the original vertices

    print("vertex count :", vertices_np.shape[0])
    # Create indices array
    indices = np.arange(vertices_np.shape[0])

    # Apply filter if index in feet_indices
    feet_mask = ~np.isin(indices, vertex_set.feet_indices)
    finger_mask = ~np.isin(indices, vertex_set.finger_indices)
    crotch_mask = ~np.isin(indices, vertex_set.crotch_indices)
    face_mask = ~np.isin(indices, vertex_set.face_indices)
    mask = feet_mask & finger_mask & crotch_mask & face_mask
    filtered_vertices = vertices_np[mask]
    filtered_indices = indices[mask]

    # sub sample the remaining indices
    subsample_factor = 20
    filtered_indices = filtered_indices[::subsample_factor]
    filtered_vertices = filtered_vertices[::subsample_factor]

    print("Remaining vertex count after filtering:", filtered_vertices.shape[0])

    # Create hover text with original indices
    vertex_indices = [f"Vertex ID: {i}" for i in filtered_indices]

    # Create a 3D scatter plot
    fig = go.Figure(data=[go.Scatter3d(
        x=filtered_vertices[:, 0],
        y=filtered_vertices[:, 1],
        z=filtered_vertices[:, 2],
        mode='markers',
        marker=dict(
            size=3,
            color=list(range(filtered_vertices.shape[0])),  # color by index
            colorscale='Viridis',
            opacity=0.8
        ),
        text=vertex_indices,
        hoverinfo='text'
    )])

    # Set layout
    fig.update_layout(
        title="Vertices with IDs",
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode='data'
        ),
        margin=dict(l=0, r=0, b=0, t=30)
    )

    # Show the figure
    fig.show()





def show_frames_on_body():
    smpl_bm = smplx.create("/home/dominik/Documents/repos/UIPSip/data/smpl_m_lbs_10_207_0_v1.0.0.pkl",
                           "smplh", num_betas=10, gender="male", device=C.device,
                           use_pca=False, flat_hand_mean=True,
                           ext="pkl").to(C.device)
    smpl_layer = SMPLLayer(model_type="smpl", gender="male",
                           num_betas=10, device=C.device,
                           use_pca=False, flat_hand_mean=True).to(C.device)

    # pose, trans = torch.load("/home/dominik/Documents/repos/UIPSip/data/result/test_split/gt/1.pt")
    # choose random .npz file in the directory
    AMASS_DIR = Path("/home/dominik/Documents/AMASS_SMPLH")
    random_npz_file = np.random.choice(list(AMASS_DIR.glob("**/*.npz")))
    amass_seq = np.load(str(random_npz_file))

    # amass_seq = np.load("/home/dominik/Documents/AMASS_SMPLH/ACCAD/Female1Running_c3d/C20 -  run to jump to walk_poses.npz")


    # amass_seq = np.load("/home/dominik/Documents/AMASS_SMPLH/HumanEva/S1/Box_1_poses.npz")
    pose = amass_seq["poses"][:, :72]
    trans = amass_seq["trans"]
    pose = torch.from_numpy(pose).to(C.device).float()
    trans = torch.from_numpy(trans).to(C.device).float()
    # trans = trans - trans[0]

    # tpose_seq = SMPLSequence.t_pose(smpl_layer)
    # pose = tpose_seq.poses
    # trans = tpose_seq.trans
    # trans[:] = torch.tensor([0,0,1])
    # trans = torch.zeros_like(trans)

    # Create rotation matrix
    rotation_matrix = torch.tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0]],
                                   dtype=trans.dtype, device=C.device)

    # Rotate translation
    make_y_up = True
    if make_y_up:

        poses, trans = transform_smpl_z_up_to_y_up(pose, trans, torch.zeros((1,10), dtype=torch.float32).repeat(pose.shape[0], 1).to(C.device), smpl_bm)
        # smpl_output = smpl_bm.forward(
        #     body_pose=pose[:, 3:].to(C.device),
        #     betas=torch.zeros((1,10), dtype=torch.float32).repeat(pose.shape[0], 1).to(C.device),
        #     transl=trans.to(C.device),
        #     global_orient=pose[:, :3].to(C.device),
        #     compute_rotations=True,
        # )
        #
        # # rotation is happening around the root joint (pelivis), hence we need center rotate the translation and account for the offset
        # center_joint_seq = smpl_output.joints[:, 0, :] # N x 3
        #
        # pelvis_trans_offset = (center_joint_seq)
        # print("pelvis trans offset:", pelvis_trans_offset)
        # center_joint_seq_rot = rotation_matrix.matmul(center_joint_seq.unsqueeze(-1)).squeeze(-1)
        # print("pelvis trans offset", center_joint_seq_rot)
        #
        # trans_rot = rotation_matrix.matmul(trans.unsqueeze(-1)).squeeze(-1)
        #
        #
        # # For the root rotation, we need to convert axis-angle to matrix, apply rotation, then convert back
        # root_rot_aa = pose[:, :3]  # Extract root rotation in axis-angle
        # root_rot_matrix = axis_angle_to_matrix(root_rot_aa)  # Convert to rotation matrix
        # rotated_root_matrix = rotation_matrix.matmul(root_rot_matrix)  # Apply rotation
        #
        # pose[:, :3] = matrix_to_axis_angle(rotated_root_matrix)  # Convert back to axis-angle
        #
        #
        # smpl_output_rot = smpl_bm.forward(
        #     body_pose=pose[:, 3:].to(C.device),
        #     betas=torch.zeros((1,10), dtype=torch.float32).repeat(pose.shape[0], 1).to(C.device),
        #     transl=trans_rot,
        #     global_orient=pose[:, :3].to(C.device),
        #     compute_rotations=True,
        # )
        #
        # center_joint_seq_y_up = smpl_output_rot.joints[:, 0, :] # N x 3
        #
        # # find the vector to match match pelvis in y_up match the original pelvis rotated
        # trans_offset = center_joint_seq_y_up - center_joint_seq_rot
        #
        # trans = trans_rot - trans_offset

    print("Trans:", trans)

    # pose, trans = torch.load("/home/dominik/Documents/repos/UIPSip/data/result/TotalCapture/gt/0.pt")
    # pose = pose.view(-1, 72)[:1000].to(C.device)
    # trans = trans.view(-1, 3)[:1000].to(C.device)

    # generate rotation around y axis, representation is axis angles
    # pose = torch.zeros_like(pose)
    # root_rot = torch.linspace(0, 10 * torch.pi, pose.shape[0])
    # pose[:, 1] = root_rot

    # set root pose to 0
    # pose[:, :3] = 0


    # trans = torch.zeros_like(trans)

    # This creates a SMPLSequence showing the T-pose
    # tpose_seq = SMPLSequence.t_pose(smpl_layer)
    tpose_seq = SMPLSequence(
        poses_body=pose[:, 3:],
        poses_root=pose[:, :3],
        smpl_layer=smpl_layer,
        trans=trans,
        name="Ground Truth"
    )
    # tpose_seq = SMPLSequence.from_amass("/home/dominik/Documents/AMASS_SMPLH/ACCAD/Female1Running_c3d/C20 -  run to jump to walk_poses.npz", smpl_layer=smpl_layer)


    ptc_clt = PointClouds(points=trans.unsqueeze(0).cpu().numpy())
    normals = tpose_seq.vertex_normals
    length = 0.02
    normals = normals / np.linalg.norm(normals, axis=-1, keepdims=True) * length

    start_ts = time.perf_counter()
    for i in range(1):
        smpl_output = smpl_bm.forward(
            body_pose=tpose_seq.poses_body,
            betas=tpose_seq.betas.repeat(tpose_seq.poses_body.shape[0], 1),
            transl=tpose_seq.trans,
            global_orient=tpose_seq.poses_root,
            compute_rotations=True,
        )
    end_ts = time.perf_counter()
    print(f"Time to compute forward pass: {end_ts - start_ts:.4f} s")
    print(f"Time per frame: {(end_ts - start_ts) / pose.shape[0]:.4f} s")
    print("min trans", trans.min(dim=0).values)
    print("Vertices min", smpl_output.vertices.min(dim=1).values.min(dim=0).values)
    print("Translation start", trans[0])
    # show the rotations at the vertices using arrows in rgb
    frames_vert = RigidBodies(
        rb_pos=smpl_output.vertices.cpu().detach().numpy(),
        rb_ori=smpl_output.vert_rot.cpu().detach().numpy(),
        radius=0.0,
        length=length,
        radius_cylinder=None,
    )

    # plot_vertices_with_id(smpl_output.vertices)
    vertices = smpl_output.vertices.cpu().detach().numpy()
    normals_r = Arrows(
        origins=vertices,
        tips=vertices + normals,
        r_base=length / 20,
        r_head=2 * length / 20,
        p=0.25,
        name="Normals",
        color=colors["blue"],
    )

    # Create a viewer
    viewer = Viewer()
    viewer.scene.floor.height = 0.0
    viewer.scene.add(tpose_seq)
    viewer.scene.add(frames_vert)
    viewer.scene.add(ptc_clt)

    print(viewer.scene.origin.rb_pos)
    #
    viewer.run()




if __name__ == "__main__":
    show_frames_on_body()
