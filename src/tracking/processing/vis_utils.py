import articulate as art
import os
import numpy as np
from tqdm import tqdm
import glob
import torch
import random
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.renderables.rigid_bodies import RigidBodies
from aitviewer.renderables.spheres import Spheres
from aitviewer.viewer import Viewer
# C.update_conf({"smplx_models": "body_model", "window_type": "pyglet"})
from config import settings, paths
smpl_layer = SMPLLayer(model_type="smpl", gender=settings.gender, device=C.device)
C.update_conf({"auto_set_floor": False,})

try:
    body_model = art.ParametricModel(paths.smpl_pkl_file)
except:
    print("ERROR: You may need to create the SMPL model. Depending on your" \
    "setup, you may need to run smpl_pkl_torch_converter.py if" \
    "the normal SMPL .pkl file does not work because of J_regressor/sparse stuff.")
    exit(1)
    
vi_mask = torch.tensor([1961, 5424, 1176, 4662, 457, 3021]) # lr wrist, lr knee, head, root
ji_mask = torch.tensor([18, 19, 4, 5, 15, 0])   # lr elbow, lr knee, head, root

# index_name = ['lhand-1', 'rhand-1', 'lknee-1', 'rknee-1', 'head-1','root-1', 'lhand-2', 'rhand-2', 'lknee-2', 'rknee-2', 'head-2','root-2']
# index_name = ['lhand-1', 'rhand-1', 'lknee-1', 'rknee-1', 'head-1','root-1']
index_name = ['left forarm', 'right forarm', 'left knee', 'right knee', 'head','root']
colors = [ "blue", "orange", "green", "red", "purple", "brown", "pink", "gray", "olive", "cyan", "magenta", "yellow"]

from scipy.spatial.transform import Rotation as R
def get_forward_direction(pose_root):
    """
    Get the forward direction based on the root joint (pelvis) orientation for each frame.
    """
    # Convert axis-angle to rotation matrix
    rotation_matrix = R.from_rotvec(pose_root).as_matrix()
    
    # Extract the forward direction (negative z-axis)
    forward_direction = -rotation_matrix[:, 2]  # z-axis is the third column, negate for forward
    
    # Normalize to get the unit vector
    unit_forward_direction = forward_direction / np.linalg.norm(forward_direction)
    
    return unit_forward_direction

def add_offset_trans(tran, pose, offset=0.1):
    for i in range(pose.shape[0]):
        root_axis_angle = pose[i, :3]  # Extract the root joint (pelvis) axis-angle for this frame
        
        # Get the forward direction based on the root orientation
        forward_direction = get_forward_direction(root_axis_angle)
        
        # Offset the pelvis by moving it ? unit forward in the facing direction
        tran[i] = tran[i] - offset* forward_direction  # Move 0.05 meter forward
    
    return tran

def FK(tran, pose, beta=torch.zeros((1, 10))):
    """
    FK using AITViewer's SMPL implementation (smpl_layer.fk)
    This guarantees identical behavior to the visualized SMPL mesh.
    """

    with torch.no_grad():
        # convert inputs
        poses_body = torch.tensor(pose[:, 3:], dtype=torch.float32)
        poses_root = torch.tensor(pose[:, :3], dtype=torch.float32)
        trans_t = torch.tensor(tran, dtype=torch.float32)

        beta_t = beta
        if not isinstance(beta_t, torch.Tensor):
            beta_t = torch.tensor(np.asarray(beta_t), dtype=torch.float32)

        if beta_t.ndim == 1:
            beta_t = beta_t.view(1, -1)

        # aitviewer viewer expects only the first 10 betas
        betas_t = beta_t[:, :10]

        # run SMPL forward kinematics
        verts, joints = smpl_layer.fk(
            poses_body=poses_body,
            betas=betas_t,
            poses_root=poses_root,
            trans=trans_t
        )

    # AITViewer fk doesn't return global rotations, return None for grot for compatibility
    return None, joints, verts

def vis_smpl(pose1,tran1, gt_pos, gt_rot, rot, beta1 = np.zeros((1,10)), video=0, vertex_ori=None, pose2=None):
    """
    Visualize one sequence. You can provide GT positions and rotations to visualize the rigid bodies.
    You can provide video=i to select the i-th 10k-frame chunk to visualize. if video=-1, it takes the last 10k frames.
    If vertex_ori is provided (6, 3, 3), it will visualize the vertex orientations as well
    for the first hundreds of frames (static, not frame-varying).
    """

    ############################ visualze the SMPL + ROT ############################
    v = Viewer()

    # --- select chunk based on video index ---
    chunk_size = 10000
    T = pose1.shape[0]

    if video == -1:
        # take last 10k frames (or fewer if sequence is shorter)
        start = max(0, T - chunk_size)
        end = T
    else:
        start = video * chunk_size
        if start >= T:
            raise ValueError(f"Video index {video} out of range for sequence length {T}")
        end = min(start + chunk_size, T)

    pose1 = pose1[start:end]
    tran1 = tran1[start:end]
    gt_pos = gt_pos[start:end]
    gt_rot = gt_rot[start:end]
    rot = rot[start:end]

    if pose2 is not None:
        pose2 = pose2[start:end]

    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=pose1[:, 3:],  poses_root=pose1[:, :3], trans=tran1, betas = beta1,  color=(0.3, 0.3, 0.3,0.8))
    v.scene.add(smpl_seq)

    if pose2 is not None:
        smpl_seq2 = SMPLSequence(smpl_layer=smpl_layer, poses_body=pose2[:, 3:],  poses_root=pose2[:, :3], trans=tran1, betas = beta1,  color=(0.3, 0.3, 0.3,0.8))
        v.scene.add(smpl_seq2)

    rbs = RigidBodies(gt_pos, gt_rot, name='OptiTrack GT RigidBodies', color=(0.0, 0.0, 1.0, 0.5)) # Blue
    v.scene.add(rbs)
    
    rbs = RigidBodies(gt_pos, rot, name='Sensors', color=(1.0, 0.0, 0.0, 0.5)) # red
    v.scene.add(rbs)

    # visualize vertices
    new_vi_mask = torch.tensor([1961, 5424, 1067, 4553, 457, 3021])  # "lh", "rh", "lk", "rk", "h", "r"

    # make sure beta is tensor
    beta_t = beta1
    if not isinstance(beta_t, torch.Tensor):
        beta_t = torch.tensor(np.asarray(beta_t), dtype=torch.float32)

    if beta_t.ndim == 1:
        beta_t = beta_t.view(1, -1)

    # FK to get vertices
    with torch.no_grad():
        poses_body = torch.tensor(pose1[:, 3:], dtype=torch.float32)
        poses_root = torch.tensor(pose1[:, :3], dtype=torch.float32)
        trans_t = torch.tensor(tran1, dtype=torch.float32)
        betas_t = beta_t[:, :10].clone()

        verts, _ = smpl_layer.fk(
            poses_body=poses_body,
            betas=betas_t,
            poses_root=poses_root,
            trans=trans_t
        )

    verts = verts.detach().cpu().numpy()  # (T, V, 3)

    # --- Vertex orientations visualization ---
    if vertex_ori is not None:
        length = 0.1
        vertex_ori_np = vertex_ori.numpy() if isinstance(vertex_ori, torch.Tensor) else np.asarray(vertex_ori)

        # Only use the 6 masked vertices
        masked_pos = verts[:, new_vi_mask, :]  # (T, 6, 3)
        T = verts.shape[0]
        S = masked_pos.shape[1]

        # Check if single-frame or sequence
        if vertex_ori_np.ndim == 3:
            # Case (6,3,3) static, expand across frames
            print("Static case")
            R_frames = np.repeat(vertex_ori_np[None, :, :, :], T, axis=0)

            # Only show first max_frames frames
            max_frames = 500

            masked_pos_full = np.full((T, S, 3), np.nan, dtype=np.float32)
            R_frames_full = np.full((T, S, 3, 3), np.nan, dtype=np.float32)

            masked_pos_full[:max_frames] = masked_pos[:max_frames]
            R_frames_full[:max_frames] = R_frames[:max_frames]

        elif vertex_ori_np.ndim == 4:
            print("Sequence case")
            # Case (T2, 6, 3,3) full sequence
            T2 = vertex_ori_np.shape[0]
            R_frames_full = np.full((T, S, 3, 3), np.nan, dtype=np.float32)
            masked_pos_full = np.full((T, S, 3), np.nan, dtype=np.float32)

            show_len = min(T, T2)
            masked_pos_full[:show_len] = masked_pos[:show_len]
            R_frames_full[:show_len] = vertex_ori_np[:show_len]

        else:
            raise ValueError(f"vertex_ori has invalid shape {vertex_ori_np.shape}")

        frames_vert = RigidBodies(
            rb_pos=masked_pos_full,
            rb_ori=R_frames_full,
            radius=0.0,
            length=length,
            radius_cylinder=None,
            name="Vertex Orientations"
        )
        v.scene.add(frames_vert)

    # pick only masked vertices
    vert_positions = verts[:, new_vi_mask, :]  # (T, 6, 3)

    sph = Spheres(vert_positions, radius=0.01, color=(0.0, 1.0, 0.0, 1.0), name="Assumed sensor locations on mesh")
    v.scene.add(sph)

    v.playback_fps = 60.0
    v.run_animations = True
    v.run()


def vis_beta(beta):
    ############################ visualze the SMPL + ROT ############################
    v = Viewer()

    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=np.zeros((1,69)),  poses_root=np.zeros((1,3)), betas = beta)
    v.scene.add(smpl_seq)

    v.playback_fps = 60.0
    v.run_animations = True
    v.run()

def vis_beta_mean(beta):
    ############################ visualze the SMPL + ROT ############################
    v = Viewer()

    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=np.zeros((1,69)),  poses_root=np.zeros((1,3)), trans = np.array([[-1, 0, 0]]))
    v.scene.add(smpl_seq)

    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=np.zeros((1,69)),  poses_root=np.zeros((1,3)), betas = beta)
    v.scene.add(smpl_seq)

    v.playback_fps = 60.0
    v.run_animations = True
    v.run()


def vis_smpl1(pose1,tran1):
    ############################ visualze the SMPL + ROT ############################
    v = Viewer()

    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=pose1[:, 3:],  poses_root=pose1[:, :3], trans=tran1, color=(0.3, 0.3, 0.3,0.8))
    v.scene.add(smpl_seq)

    v.playback_fps = 60.0
    v.run_animations = True
    v.run()


def vis_acc(sync_acc, acc, gt_acc, new_order, offset=10):
    ############################ qualify the acceleration ############################


    # Plotting the data
    for i in range(settings.S):
        s = new_order[i]
        plt.figure(figsize=(50, 70))
        plt.plot(np.array(sync_acc[:, s, 0]) , label=f"synth S{s} x", color="red", linestyle="--", linewidth=1)
        plt.plot(np.array(acc[:, s, 0]), label=f"sensor S{s} x", color="red", linewidth=1)
        plt.plot(np.array(gt_acc[:, s, 0]), label=f"optitrack S{s} x", color="red", linestyle=":", linewidth=1)
        
        plt.plot(np.array(sync_acc[:,s, 1]+offset) , label=f"synth S{s} y", color="green", linestyle="--", linewidth=1)
        plt.plot(np.array(acc[:, s, 1]+offset), label=f"sensor S{s} y", color="green", linewidth=1)
        plt.plot(np.array(gt_acc[:, s, 1]+offset), label=f"optitrack S{s} y", color="green", linestyle=":", linewidth=1)

        plt.plot(np.array(sync_acc[:, s, 2]+2*offset) , label=f"synth S{s} z", color="blue", linestyle="--", linewidth=1)
        plt.plot(np.array(acc[:, s, 2]+2*offset), label=f"sensor S{s} z", color="blue", linewidth=1)
        plt.plot(np.array(gt_acc[:,s, 2]+2*offset), label=f"optitrack S{s} z", color="blue", linestyle=":", linewidth=1)

        plt.plot(np.linalg.norm(np.array(sync_acc[:, s]), axis=1)+4*offset , label=f"norm synth S{s}", color="black", linestyle="--", linewidth=1)
        plt.plot(np.linalg.norm(np.array(acc[:, s]), axis=1)+4*offset, label=f"norm sensor S{s}", color="black", linestyle="-", linewidth=1)
        plt.plot(np.linalg.norm(np.array(gt_acc[:, s]), axis=1)+4*offset, label=f"norm opti S{s}", color="black", linestyle=":", linewidth=1)
    
    # Adding titles and labels
        plt.title(f"Comparison of Synthetic vs Sensor vs Optitrack accelerations (Sensor {s})")
        plt.xlabel("Time Sequence")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        plt.show()


def vis_uwb(uwb, uwb2, name1, name2):

    # Plotting the data
    plt.figure(figsize=(20, 10))

    plt.plot(list(uwb[:, 0, 1]) , label=f"{name1} dist(0, 1)", color="blue", linewidth=1)
    plt.plot(list(uwb2[:, 0, 1]) , label=f"{name2} dist(0, 1)", color="blue", linestyle="--", linewidth=1)

    plt.plot(list(uwb[:, 1, 2]) , label=f"{name1} dist(1, 2)", color="red", linewidth=1)
    plt.plot(list(uwb2[:, 1, 2]) , label=f"{name2} dist(1, 2)", color="red", linestyle="--", linewidth=1)

    plt.plot(list(uwb[:, 3, 4]) , label=f"{name1} dist(3, 4)", color="green", linewidth=1)
    plt.plot(list(uwb2[:, 3, 4]) , label=f"{name2} dist(3, 4)", color="green", linestyle="--", linewidth=1)

    plt.plot(list(uwb[:, 4, 5]) , label=f"{name1} dist(4, 5)", color="green", linewidth=1)
    plt.plot(list(uwb2[:, 4, 5]) , label=f"{name2} dist(4, 5)", color="green", linestyle="--", linewidth=1)

    # Adding titles and labels
    plt.title(f"Comparison of {name1} vs {name2} of UWB")
    plt.xlabel("Time Sequence")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()


def vis_acc2(new_order, acc1, acc2, name1, name2, offset=10):
    ############################ qualify the acceleration ############################


    # Plotting the data
    for i in range(settings.S):
        s = new_order[i]
        plt.figure(figsize=(50, 70))
        plt.plot(np.array(acc1[:, s, 0]) , label=f"{name1} x", color="red", linestyle="--", linewidth=1)
        plt.plot(np.array(acc2[:, s, 0]), label=f"{name2} x", color="red", linewidth=1)
        
        plt.plot(np.array(acc1[:,s, 1]+offset) , label=f"{name1} y", color="green", linestyle="--", linewidth=1)
        plt.plot(np.array(acc2[:, s, 1]+offset), label=f"{name2} y", color="green", linewidth=1)

        plt.plot(np.array(acc1[:, s, 2]+2*offset) , label=f"{name1} z", color="blue", linestyle="--", linewidth=1)
        plt.plot(np.array(acc2[:, s, 2]+2*offset), label=f"{name2} z", color="blue", linewidth=1)

        plt.plot(np.linalg.norm(np.array(acc1[:, s]), axis=1)+4*offset , label=f"norm {name1}", color="black", linestyle="--", linewidth=1)
        plt.plot(np.linalg.norm(np.array(acc2[:, s]), axis=1)+4*offset, label=f"norm {name2} ", color="black", linestyle="-", linewidth=1)
    
    # Adding titles and labels
        plt.title(f"Comparison of {name1} vs {name2} accelerations (Sensor {s})")
        plt.xlabel("Time Sequence")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        plt.show()


def vis_angle(opt_rot, syn_rot, name1="Sensor", name2="Synthetic"):

    angles = art.math.angular.angle_between(torch.tensor(opt_rot).view(-1,3,3), torch.tensor(syn_rot).view(-1,3,3)).numpy()
    angles = angles.reshape(-1,settings.S)
    angles = np.degrees(angles)

    # Plotting the data
    plt.figure(figsize=(20, 10))
    for i in range(settings.S):
        if i >= len(index_name):
            print("Warning: vis_angle: index_name length less than sensors")
            continue
        plt.plot( list(angles[:,i]) , label=f"{index_name[i]}", color=colors[i], linewidth=1)


    # Adding titles and labels
    plt.title(f"Angles between {name1} vs {name2} Readings")
    plt.xlabel("Time Sequence")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()


def vis_smpl_mounting(pose, tran, R_Li_Bi, beta=np.zeros((1,10)), scale=0.05):
    """
    Visualize sensor-to-bone rotations R_Li^Bi inside AITViewer without Open3D.
    - Draw SMPL body
    - Compute FK -> joint positions + bone world rotations
    - Place colored spheres at each joint used by sensors
    - Place small RigidBodies at those joints showing sensor-frame axes
    """

    v = Viewer()

    # --- SMPL sequence ---
    smpl_seq = SMPLSequence(
        smpl_layer=smpl_layer,
        poses_body=pose[:, 3:],
        poses_root=pose[:, :3],
        trans=tran,
        betas=beta,
        color=(0.4, 0.4, 0.4, 0.7)
    )
    v.scene.add(smpl_seq)

    # --- FK for joints ---
    beta_t = torch.tensor(beta, dtype=torch.float32)
    _, joints, _ = FK(tran, pose, beta_t)
    joints = joints[0].detach().cpu().numpy()  # (J,3)

    # --- Compute bone world rotations R_Bi^W from SMPL FK ---
    pose_tensor = torch.tensor(pose, dtype=torch.float32).view(-1,24,3)
    R_bone = art.math.axis_angle_to_rotation_matrix(pose_tensor)[0].detach().cpu().numpy()  # (24,3,3)

    # --- Create spheres + axes for each sensor ---
    sensor_positions = []
    sensor_rotations = []

    for i in range(len(ji_mask)):
        bone_idx = int(ji_mask[i])
        p = joints[bone_idx]  # bone world position

        # sphere at bone position
        sensor_positions.append(p)

        # sensor world rotation: R_s^W = R_b^W @ R_Li^Bi.T
        R_li_bi = R_Li_Bi[i].detach().cpu().numpy() if hasattr(R_Li_Bi[i],"detach") else R_Li_Bi[i]
        R_s_w = R_bone[bone_idx] @ R_li_bi.T

        sensor_rotations.append(R_s_w)

    sensor_positions = np.array(sensor_positions)
    sensor_rotations = np.array(sensor_rotations)

    # --- Visualize spheres marking mounted sensor locations ---
    sph = Spheres(sensor_positions, radius=scale, color=(1.0, 0.2, 0.2, 1.0))
    v.scene.add(sph)

    # --- Visualize sensor axes using RigidBodies ---
    rb = RigidBodies(sensor_positions, sensor_rotations,
                     name='mounting',
                     color=(1.0, 0.0, 0.0, 0.5))
    v.scene.add(rb)

    v.playback_fps = 60.0
    v.run()


def vis_smpl_vertices(pose, tran, beta=np.zeros((1,10)), n_verts=20, radius=0.01, front=True):
    """
    Visualize a subset of SMPL mesh vertices using FK and show them in aitviewer
    next to the SMPL mesh similar to how RigidBodies are visualized.

    - pose: (T,72) axis-angle
    - tran: (T,3)
    - beta: (1,10)
    - n_verts: number of vertices to display
    """

    if front == True:
        pose = pose[:5000]
        tran = tran[:5000]
    elif front == False:
        pose = pose[-5000:]
        tran = tran[-5000:]
    else:
        pass

    v = Viewer()

    smpl_seq = SMPLSequence(
        smpl_layer=smpl_layer,
        poses_body=pose[:, 3:],
        poses_root=pose[:, :3],
        trans=tran,
        betas=beta,
        color=(0.5, 0.5, 0.5, 0.5)
    )
    v.scene.add(smpl_seq)

    if not isinstance(beta, torch.Tensor):
        beta = torch.tensor(np.asarray(beta), dtype=torch.float32)

    if beta.ndim == 1:
        beta = beta.view(1, -1)

    if beta.shape[1] == 10:
        beta300 = torch.zeros((beta.shape[0], 300), dtype=torch.float32)
        beta300[:, :10] = beta
        beta = beta300

    _, _, verts = FK(tran, pose, beta)
    verts = verts.detach().cpu().numpy()  # (T, V, 3)

    # compare FK verts vs aitviewer
    with torch.no_grad():
        poses_body = torch.tensor(pose[:, 3:], dtype=torch.float32)
        poses_root = torch.tensor(pose[:, :3], dtype=torch.float32)
        trans_t = torch.tensor(tran, dtype=torch.float32)
        betas_t = torch.tensor(beta[:, :10], dtype=torch.float32) if beta.shape[1] >= 10 else torch.tensor(beta, dtype=torch.float32)

        ait_verts, _ = smpl_layer.fk(
            poses_body=poses_body,
            betas=betas_t,
            poses_root=poses_root,
            trans=trans_t
        )
        ait_verts = ait_verts.detach().cpu().numpy()

    print("[DEBUG] FK min y (frame 0):", verts[0, :, 1].min())
    print("[DEBUG] AIT min y (frame 0):", ait_verts[0, :, 1].min())
    print("[DEBUG] Y offset (AIT - FK):", ait_verts[0, :, 1].min() - verts[0, :, 1].min())

    # select evenly spaced vertices
    V = verts.shape[1]
    idx = np.linspace(0, V - 1, n_verts).astype(int)

    # build positions and dummy rotations 
    vert_positions = verts[:, idx, :]  # (T, n_verts, 3)

    # --- optional spheres for clearer points (regular sampled verts) ---
    sph = Spheres(vert_positions, radius=radius, color=(0.0, 1.0, 0.0, 1.0))
    v.scene.add(sph)


    v.playback_fps = 60.0
    v.run()


def plot_velocities(vel_mag, vel_mag_before, new_order, vmax, fps):
    """
    Visualize per-sensor velocity magnitudes and the rejection threshold.

    Args:
        vel_mag: (N-1, S) array of velocity magnitudes in m/s (after smoothing)
        vel_mag_before: (N-1, S) array of velocity magnitudes in m/s (before smoothing)
        vmax: maximum allowed human velocity (m/s)
        fps: sampling rate (Hz), only used for labeling
    """
    import matplotlib.pyplot as plt

    N1, S = vel_mag.shape
    S=2
    thresh = 2 * vmax
    S=2
    fig, axes = plt.subplots(S, 1, figsize=(14, 3 * S), sharex=True)
    if S == 1:
        axes = [axes]

    for s in range(S):
        ax = axes[s]
        ax.plot(vel_mag_before[:, s], label=f"S{new_order[s]} |v| before", linestyle="--", linewidth=1, color="blue")
        ax.plot(vel_mag[:, s], label=f"S{new_order[s]} |v| after", linewidth=2, color="red")
        ax.axhline(thresh, color="orange", linestyle="--", linewidth=1, label=f"2*vmax = {thresh:.2f} m/s")
        ax.set_ylabel(f"S{new_order[s]} (m/s)")
        ax.legend(loc="upper right")

    axes[-1].set_xlabel(f"Frame (fps={fps})")
    plt.tight_layout()
    plt.show()