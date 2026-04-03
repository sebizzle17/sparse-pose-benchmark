
import argparse
from datetime import datetime
import sys
import traceback
import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import torch
import articulate as art
import inspect
import smplx
print("Using local smplx?: ", inspect.getfile(smplx.body_models))

import pyarrow.parquet as pq
import math
import ast
import vis_utils as vl
from config import paths
from config import settings
from articulate import math as M
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from aitviewer.configuration import CONFIG as C
C.update_conf({"device": "cuda:0" if torch.cuda.is_available() else "cpu"})
print("Using device: ", C.device)
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence

C.update_conf({"auto_set_floor": False,})

# Helper function to get torch.device consistently
def get_device():
    """Return torch.device for SMPL and optimization."""
    return C.device if isinstance(C.device, torch.device) else torch.device(C.device)

# Helper: Convert numpy/array-like or tensor to torch.Tensor on the given device
def to_tensor(x, device=None, dtype=torch.float32):
    """Convert numpy/array-like or tensor to torch.Tensor on the given device."""
    if device is None:
        device = get_device()
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.tensor(x, dtype=dtype, device=device)

smpl_layer = SMPLLayer(model_type="smpl", gender=settings.gender, device=C.device)

# new order for the sensors
new_order = [1,2,4,5,3,0]
assert(len(new_order)==settings.S), "set the correct new order for the sensors"

'''
data folder structure
data/
    imu_uwb_opt/processed_data/
            2024_xxxxx/imu_gt.csv
    xsens/smpl_gt/
        xxxxxx.npz

ax,ay,az,gx,gy,gz,mx,my,mz,     ---- raw IMU data (not transformed)
x_gt,y_gt,z_gt,                 ----optitrack position
qx_gt,qy_gt,qz_gt,qw_gt,        ----optitrack orientation
qw,qx,qy,qz,                    ---- estimated IMU orientation 
ax_world_no_gravity,ay_world_no_gravity,az_world_no_gravity ----acceleration in sensor frame


xsens: x, y, z (y-up), right-handed
opti recorded frame: x left, y backwards, z up, right-handed
sensor frame: (long arrow) forward = x, (short arrow) left = y, up = z, right-handed
(e.g. when looked from behind the person, the pelvis/lower back sensor 0 has x up, y left, z back)

0-5/6-11:           pelvis, lr wrists, head, lr knee   0,1,2,3,4,5    6,7,8,9,10,11
synthetic order:    lr wrist, lr knee, head, root      1,2,4,5,3,0,    7,8,10,11,9,6

CONVENTION:
R_a_b = Rotation from a to b = Rotatation of a in b
This is the same as other conventions: R_a^b, b_R_a, ^bR_a

RIGID BODY OPTITRACK & SENSOR AXIS: (when looking on top of the sensor, main arrow pointing up). 
The sensor gets rotated already in src/tracking/uwb_wearables/recording/processing/utils/orientation_estimator.py
into this OptiTrack frame.

    X ---o Z
         |
         |
         Y
From this results the R_rb_sensor matrix.

'''
ji_mask = torch.tensor([18, 19, 4, 5, 15, 0])   # lr elbow, lr knee, head, root
new_vi_mask = torch.tensor([1961, 5424, 1067, 4553, 457, 3021]) # "lh", "rh", "lk", "rk", "h", "r"

R_rb_sensor = np.array([
    [0, -1, 0], 
    [1, 0, 0], 
    [0, 0, 1.0]
]).T

# rotates optitrack z-up to general y-up
R_x_90cw = torch.tensor([
            [1.0,  0.0,  0.0],
            [0.0,  0.0,  1.0],
            [0.0, -1.0,  0.0]
        ], dtype=torch.float32)

def get_back_manual_cutoff(info_csv_path, sequence):
    """
    Read back_manual_cutoff for a given sequence from info.csv.
    Returns:
        int: number of frames to cut from the back.
             -1 means no cutting.
    """
    if info_csv_path is None or not os.path.exists(info_csv_path):
        print("Warning: info.csv path is invalid.")
        return -1

    df = pd.read_csv(info_csv_path)
    if "person1" not in df.columns or "back_manual_cutoff" not in df.columns:
        print("Warning: info.csv missing required columns 'person1' or 'back_manual_cutoff'.")
        return -1

    row = df[df["person1"] == sequence]
    if len(row) == 0:
        print(f"Warning: Sequence '{sequence}' not found in info.csv.")
        return -1

    try:
        return int(row.iloc[0]["back_manual_cutoff"])
    except Exception:
        return -1
    
def make_vertex_mask(
    total_vertices: int,
    exclude_vertices=None,
    include_vertices=None,
    device=None,
):
    """
    Create a boolean mask over vertices.

    Exactly one of exclude_vertices or include_vertices can be provided.
    Returns: mask (V,) torch.bool
    """
    if device is None:
        device = get_device()

    mask = torch.ones(total_vertices, dtype=torch.bool, device=device)

    if include_vertices is not None:
        mask[:] = False
        mask[include_vertices] = True

    if exclude_vertices is not None:
        mask[exclude_vertices] = False

    return mask


def masked_l2_loss(pred, target, mask):
    """
    pred, target: (..., K, 3)
    mask: (K,) boolean
    """
    diff = pred - target
    diff = diff[..., mask, :]
    return torch.mean(torch.sum(diff * diff, dim=-1))


def select_vertices(vertices, mask):
    """
    vertices: (K,) tensor of vertex indices
    mask: (K,) boolean
    """
    return vertices[mask]

# FK helper using AITViewer's SMPL implementation
def FK(tran, pose, beta=torch.zeros((1, 10))):
    """FK using AITViewer's SMPL implementation (smpl_layer.fk).
    This guarantees identical behavior to the visualized SMPL mesh.
    Args:
        tran: (T,3) translations
        pose: (T,72) axis-angle (root+body)
        beta: (1,10) or compatible, will be truncated to 10 betas.
    Returns:
        grot (None for compatibility), joints, verts
    """
    with torch.no_grad():
        device = get_device()
        if not isinstance(pose, torch.Tensor):
            pose = torch.tensor(pose, dtype=torch.float32, device=device)
        if not isinstance(tran, torch.Tensor):
            tran = torch.tensor(tran, dtype=torch.float32, device=device)

        poses_body = pose[:, 3:]
        poses_root = pose[:, :3]
        trans_t = tran

        beta_t = beta
        if not isinstance(beta_t, torch.Tensor):
            beta_t = torch.tensor(np.asarray(beta_t), dtype=torch.float32, device=device)
        else:
            beta_t = beta_t.to(device=device, dtype=torch.float32)
        if beta_t.ndim == 1:
            beta_t = beta_t.view(1, -1)

        # AITViewer SMPL uses only the first 10 betas
        betas_t = beta_t[:, :10]

        verts, joints = smpl_layer.fk(
            poses_body=poses_body,
            betas=betas_t,
            poses_root=poses_root,
            trans=trans_t,
        )

    return None, joints, verts


def get_shape(csv_file):
    df = pd.read_csv(csv_file, skipinitialspace=True)
    df["Beta"] = df["Beta"].apply(ast.literal_eval)
    name_to_beta = df.set_index('name').to_dict(orient='index')
    return name_to_beta


def smooth_quaternions_slerp(q, window=21):
    """
    SLERP-based moving average smoothing.
    q: (T,4) quaternion sequence in (w,x,y,z) or (x,y,z,w) format
    window: odd integer (smoothing strength)
    """
    from scipy.spatial.transform import Rotation as R

    assert window % 2 == 1, "Window size must be odd."
    T = q.shape[0]
    half = window // 2

    # Ensure contiguous representation
    qs = q.clone()
    for t in range(1, T):
        if torch.dot(qs[t], qs[t-1]) < 0:
            qs[t] = -qs[t]

    qs_np = qs.cpu().numpy()
    out = np.zeros_like(qs_np)

    for t in range(T):
        start = max(0, t - half)
        end   = min(T, t + half + 1)
        segment = qs_np[start:end]

        # SLERP average implemented via normalized sum in tangent space
        rot = R.from_quat(segment)
        mean_rot = rot.mean()  # built-in robust quaternion averaging
        out[t] = mean_rot.as_quat()

    out = torch.tensor(out, dtype=q.dtype, device=q.device)
    return out / out.norm(dim=-1, keepdim=True)

def raw_process_optitrack(pos_wo, rot_wo, new_order, cutoff_hz=20.0, fps=60.0, vmax=3.0, visualize_angles=False, visualize_velocity=False):
    """
    Preprocess raw OptiTrack positions and rotations.
    - Low-pass filter positions (Butterworth).
    - Interpolate missing samples (positions + rotations) using SLERP for quaternions.
    - Fix quaternion flipping by enforcing temporal continuity.
    - Remove extreme velocities: ||v|| > 2*vmax.

    Args:
        pos_wo: (N,S,3) numpy array
        rot_wo: (N,S,4) numpy array in (qw,qx,qy,qz) format
        cutoff_hz: low-pass cutoff
        fps: sampling frequency
        vmax: human max m/s in motion. Everything > 2*vmax is removed.

    Returns:
        pos_wo_filt, rot_wo_fixed
    """
    from scipy.signal import butter, filtfilt
    from scipy.spatial.transform import Slerp, Rotation as R

    FLIP_THRESH_DEG = 160
    N, S, _ = pos_wo.shape

    ### Visualize velocities before processing ###
    vel_before = np.zeros((N-1, S, 3))
    vel_before[:] = pos_wo[1:] - pos_wo[:-1]
    vel_mag_before = np.linalg.norm(vel_before * fps, axis=2)  # convert frame‑diff to m/s

    ### LOW‑PASS POSITIONS ###
    b, a = butter(2, cutoff_hz / (0.5 * fps), btype="low")
    pos_lp = np.zeros_like(pos_wo)
    for s in range(S):
        for d in range(3):
            pos_lp[:, s, d] = filtfilt(b, a, pos_wo[:, s, d])

    # Additional Savitzky–Golay smoothing to OptiTrack positions
    pos_lp = savgol_filter(pos_lp, window_length=41, polyorder=3, axis=0)

    ### FIX QUATERNION FLIPPING ###
    rot_fixed = rot_wo.copy()
    for s in range(S):
        for t in range(1, N):
            if np.dot(rot_fixed[t-1, s], rot_fixed[t, s]) < 0:
                rot_fixed[t, s] *= -1

    ### VISUALIZE RAW ANGULAR DIFFERENCES BEFORE TRUE-FLIP FIX ###
    if visualize_angles:
        angles_raw = np.zeros((N-1, S))
        for s in range(S):
            for t in range(1, N):
                q_prev = R.from_quat(rot_fixed[t-1, s])
                q_curr = R.from_quat(rot_fixed[t, s])
                d = q_prev.inv() * q_curr
                angles_raw[t-1, s] = d.magnitude()

    ### DETECT AND FIX 180° OPTITRACK FLIPS ###
    rot_unflipped = rot_fixed.copy()
    for s in range(S):
        for t in range(1, N):
            q_prev = R.from_quat(rot_unflipped[t-1, s])
            q_curr = R.from_quat(rot_unflipped[t, s])

            d = q_prev.inv() * q_curr
            angle = d.magnitude()

            if angle > np.deg2rad(FLIP_THRESH_DEG):
                axis = d.as_rotvec()
                axis /= np.linalg.norm(axis)
                correction = R.from_rotvec(axis * np.pi)
                rot_unflipped[t, s] = (correction * q_curr).as_quat()

    ### VISUALIZE  ###
    if visualize_angles:
        angles_post = np.zeros((N-1, S))
        for s in range(S):
            for t in range(1, N):
                q_prev = R.from_quat(rot_unflipped[t-1, s])
                q_curr = R.from_quat(rot_unflipped[t, s])
                d = q_prev.inv() * q_curr
                angles_post[t-1, s] = d.magnitude()

        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(S, 1, figsize=(14, 3*S), sharex=True)
        plt.subplots_adjust(hspace=0.4)
        if S == 1:
            axes = [axes]

        for si in range(S):
            ax = axes[si]
            ax.plot(angles_raw[:, si], color='red', alpha=0.7, label='Before fix', linestyle="--", linewidth=1)
            ax.plot(angles_post[:, si], color='green', alpha=0.7, label='After fix', linestyle="-", linewidth=1)
            ax.set_ylabel(f"S{si} angle (rad)")
            ax.legend(loc="upper right")

        axes[-1].set_xlabel("Frame")
        fig.suptitle("Angular difference per sensor before and after flip correction")
        plt.tight_layout()
        plt.show()

    rot_fixed = rot_unflipped

    ### LOW‑PASS SMOOTHING OF ROTATIONS ###
    N_local, S_local, _ = rot_fixed.shape
    rot_smoothed = np.zeros_like(rot_fixed)
    for s in range(S_local):
        q = torch.tensor(rot_fixed[:, s, :], dtype=torch.float32)
        q_s = smooth_quaternions_slerp(q)
        rot_smoothed[:, s, :] = q_s.cpu().numpy()
    rot_fixed = rot_smoothed

    ### INTERPOLATION (POS + ROT) ###
    # detect invalid samples (nan)
    valid = ~np.isnan(pos_lp).any(axis=2)
    pos_interp = pos_lp.copy()
    rot_interp = rot_fixed.copy()

    for s in range(S):
        good_idx = np.where(valid[:, s])[0]
        num_missing = N - len(good_idx)

        print(f"Sensor {s}: Interpolating {num_missing} / {N} missing frames")
        if num_missing == 0:
            # no interpolation needed
            pos_interp[:, s] = pos_lp[:, s]
            rot_interp[:, s] = rot_fixed[:, s]
            continue

        # position interpolation
        for d in range(3):
            pos_interp[:, s, d] = np.interp(
                np.arange(N),
                good_idx,
                pos_lp[good_idx, s, d]
            )

        # quaternion interpolation using proper Slerp
        times = good_idx
        key_rots = R.from_quat(rot_fixed[good_idx, s])
        slerp = Slerp(times, key_rots)
        rot_interp[:, s] = slerp(np.arange(N)).as_quat()

    # ### REMOVE EXTREME VELOCITIES ###
    vel = np.zeros((N-1, S, 3))
    vel[:] = pos_interp[1:] - pos_interp[:-1]
    vel_mag = np.linalg.norm(vel * fps, axis=2)  # convert frame‑diff to m/s

    # Optional velocity visualization
    if visualize_velocity:
        vl.plot_velocities(vel_mag, vel_mag_before, new_order, vmax=vmax, fps=fps)

    bad = vel_mag > (2 * vmax)
    bad_frames = np.any(bad, axis=1)

    # mark as nan
    clean_pos = pos_interp.copy()
    clean_rot = rot_interp.copy()
    clean_pos[1:][bad_frames] = np.nan
    clean_rot[1:][bad_frames] = np.nan

    # re‑interpolate again after removal
    for s in range(S):
        good_idx = np.where(~np.isnan(clean_pos[:, s]).any(axis=1))[0]
        if len(good_idx) < 2:
            continue
        print(f"Sensor {s}: Re-interpolating after velocity cleaning, {N - len(good_idx)} / {N} frames")
        for d in range(3):
            clean_pos[:, s, d] = np.interp(
                np.arange(N),
                good_idx,
                clean_pos[good_idx, s, d]
            )
        from scipy.spatial.transform import Slerp, Rotation as R
        times2 = good_idx
        key_rots2 = R.from_quat(clean_rot[good_idx, s])
        slerp2 = Slerp(times2, key_rots2)
        query = np.arange(N)
        query_clamped = np.clip(query, times2[0], times2[-1])
        clean_rot[:, s] = slerp2(query_clamped).as_quat()

    return clean_pos, clean_rot


def convert_all(R_wa_wb, pose_wa=None, tran_wa=None, opt_pos_wa=None, opt_rot_wa=None, rot_wa=None, acc_wa=None, R_v_w=None):
    """
    Convert all motion and rigid-body data from one world 
    into another world, e.g. aitviewer
    This is just to align the coordinate systems as one would do in simple preprocessing scripts.

    Args:
        R_wa_wx: (3,3) rotation matrix torch or numpy
        pose_wa: (N,72)
        tran_wa: (N,3)
        opt_pos_wa: (N,S,3)
        opt_rot_wa: (N,S,3,3)
        rot_wa: (N,S,3,3)

    Returns:
        pose_wx_vis, tran_wx_vis, opt_pos_wx_vis, opt_rot_wx_vis, rot_wx_vis
    """
    # if exporting:
    # import torch as torch
    # import numpy as np
    # from articulate import math as M
    # import articulate as art
    if R_wa_wb is not None and isinstance(R_wa_wb, torch.Tensor): R_wa_wb = R_wa_wb.numpy()
    if pose_wa is not None and isinstance(pose_wa, torch.Tensor): pose_wa = pose_wa.numpy()
    if tran_wa is not None and isinstance(tran_wa, torch.Tensor): tran_wa = tran_wa.numpy()
    if opt_pos_wa is not None and isinstance(opt_pos_wa, torch.Tensor): opt_pos_wa = opt_pos_wa.numpy()
    if opt_rot_wa is not None and isinstance(opt_rot_wa, torch.Tensor): opt_rot_wa = opt_rot_wa.numpy()
    if rot_wa is not None and isinstance(rot_wa, torch.Tensor): rot_wa = rot_wa.numpy()
    if acc_wa is not None and isinstance(acc_wa, torch.Tensor): acc_wa = acc_wa.numpy()

    # ensure rotations are rotation matrices, not axis‑angle 
    # opt_rot_wa: expected (N,S,3,3)
    if opt_rot_wa is not None and opt_rot_wa.ndim == 3 and opt_rot_wa.shape[-1] == 3:
        # axis‑angle input → convert
        aa = torch.tensor(opt_rot_wa, dtype=torch.float32).view(-1, 3)
        R = M.axis_angle_to_rotation_matrix(aa).view(opt_rot_wa.shape[0], opt_rot_wa.shape[1], 3, 3)
        opt_rot_wa = R.numpy()

    # rot_wa: expected (N,S,3,3)
    if rot_wa is not None and rot_wa.ndim == 3 and rot_wa.shape[-1] == 3:
        aa = torch.tensor(rot_wa, dtype=torch.float32).view(-1, 3)
        R = M.axis_angle_to_rotation_matrix(aa).view(rot_wa.shape[0], rot_wa.shape[1], 3, 3)
        rot_wa = R.numpy()
        
    if R_v_w is not None and isinstance(R_v_w, torch.Tensor):
        R_v_w = R_v_w.numpy()

    if pose_wa is not None:
        # root
        pose_wb = pose_wa.copy()
        root_aa_wa = pose_wa[:, :3]
        R_root_wa = M.axis_angle_to_rotation_matrix(torch.tensor(root_aa_wa, dtype=torch.float32))
        R_root_wb = torch.zeros_like(R_root_wa)
        for n in range(R_root_wa.shape[0]):
            R_root_wb[n] = torch.tensor(R_wa_wb, dtype=torch.float32) @ R_root_wa[n]

        aa_root_wb = art.math.rotation_matrix_to_axis_angle(R_root_wb.view(-1,3,3)).view(-1,3).numpy()
        pose_wb[:, :3] = aa_root_wb
    else:
        pose_wb = None

    # translation
    if tran_wa is not None:
        tran_wb = (R_wa_wb @ tran_wa.T).T
    else:
        tran_wb = None
    
    # optitrack gt sensor positions
    if opt_pos_wa is not None:
        opt_pos_wb = opt_pos_wa.copy().reshape(-1,3)
        opt_pos_wb = (R_wa_wb @ opt_pos_wb.T).T.reshape(opt_pos_wa.shape)
    else:
        opt_pos_wb = None
    
    # optitrack gt rotations
    if opt_rot_wa is not None:
        # detect quaternion input: shape (...,4)
        if opt_rot_wa.shape[-1] == 4:
            opt_rot_flat = torch.tensor(opt_rot_wa.reshape(-1, 4), dtype=torch.float32)
            opt_rot_wa_mat = art.math.quaternion_to_rotation_matrix(opt_rot_flat).view(
                opt_rot_wa.shape[0], opt_rot_wa.shape[1], 3, 3
            ).numpy()
        else:
            # already rotation matrices
            opt_rot_wa_mat = opt_rot_wa

        opt_rot_wb = np.zeros_like(opt_rot_wa_mat)
        for n in range(opt_rot_wa_mat.shape[0]):
            for s in range(opt_rot_wa_mat.shape[1]):
                opt_rot_wb[n, s] = R_wa_wb @ opt_rot_wa_mat[n, s]
    else:
        opt_rot_wb = None

    # sensor rotations
    if rot_wa is not None:
        rot_wb = np.zeros_like(rot_wa)
        for n in range(rot_wa.shape[0]):
            for s in range(rot_wa.shape[1]):
                rot_wb[n, s] = R_wa_wb @ rot_wa[n, s]
    else:
        rot_wb = None

    if acc_wa is not None:
        acc_wb = np.zeros_like(acc_wa)
        for n in range(acc_wa.shape[0]):
            for s in range(acc_wa.shape[1]):
                acc_wb[n, s] = R_wa_wb @ acc_wa[n, s]
    else:
        acc_wb = None

    if R_v_w is not None:
        for s in range(R_v_w.shape[0]):
            R_v_w[s] = R_wa_wb @ R_v_w[s]

    return pose_wb, tran_wb, opt_pos_wb, opt_rot_wb, rot_wb, acc_wb, R_v_w


def _syn_acc(v, smooth_n=4):
    r"""
    Synthesize accelerations from vertex positions.

    @param v: position samples, shape (N, J, 3).
    @param smooth_n: differentiation window size
    @return: numpy array of accelerations
    """
    device = v.device if isinstance(v, torch.Tensor) else get_device()

    if isinstance(v, torch.Tensor):
        v = v.detach().cpu().numpy()
    else:
        v = np.asarray(v)

    mid = smooth_n // 2
    acc = np.stack([(v[i] + v[i + 2] - 2 * v[i + 1]) * 3600 for i in range(0, len(v) - 2)])
    acc = np.concatenate((np.zeros_like(acc[:1]), acc, np.zeros_like(acc[:1])))
    if mid != 0:
        acc[smooth_n:-smooth_n] = np.stack(
            [(v[i] + v[i + smooth_n * 2] - 2 * v[i + smooth_n]) * 3600 / smooth_n ** 2
             for i in range(0, len(v) - smooth_n * 2)])
    
    return torch.tensor(acc, device=device, dtype=torch.float32)

def _syn_uwb(p):
    """
    Synthesize UWB value from joint positions (3D data).
    Computes distance matrix between all UWB sensors.

    @param p: position samples, shape (N, S, 3).
    @return: distance matrix per frame, shape (N, S, S)
    """
    device = p.device if isinstance(p, torch.Tensor) else get_device()

    if isinstance(p, torch.Tensor):
        p = p.detach().cpu().numpy()
    else:
        p = np.asarray(p)

    p_expanded = p[:, :, np.newaxis, :]  # shape: (N, S, 1, 3)
    dist_matrix = np.linalg.norm(p_expanded - p[:, np.newaxis, :, :], axis=-1) # Euclidean distance between each pair
    return torch.tensor(dist_matrix, device=device, dtype=torch.float32)

def process_uwb_matrix(uwb_file, new_uwb, uwb_seqs):
    """
    Read CSV file containing pairwise distances between sensors,
    reconstructs these into full square matrices (one matrix per sequence),
    reorders the sensors into consistent layout, and saves a dictionary of these matrices as a .npz file.

    @param uwb_file: Path to CSV file in which there is one row of distance reading per sensor pair
    @param new_uwb: Path to save the processed .npz file
    @param uwb_seqs: List or array of unique sequence IDs that should be processed
    @return: None
    """
    # save as dictionary
    # sequence, distance_gt, distance_filt  N*S*S N*S*S
    print("Creating uwb matrix ...")
    uwb_seqs = np.unique(uwb_seqs)
    uwb_df = pd.read_csv(uwb_file)
    uwb_df = uwb_df.sort_values(["sequence", "timestamp", "endpoints"]).reset_index(drop=True)
    uwb_dict = {}

    for seq_id in tqdm(uwb_seqs):
        # get all rows with that sequence id
        distances_df = uwb_df[uwb_df['sequence']==seq_id] 
        
        # if distances_df.shape[0]!=settings.possible_combinations:
        #     print('!!! abnormal distances paris num, got',distances_df.shape[0], "instead ", settings.possible_combinations, "at index: ", seq_id, " file: ", uwb_file)
        
        # cleaned signal
        distances_filtered = np.zeros((settings.S,settings.S))
        # ground truth distances from optitrack
        distances_gt = np.zeros((settings.S,settings.S))

        # Iterates over lower triangle of distance matrices, just retrieving stored gt and filtered distances
        for i in range(1, settings.S): 
            for j in range(i): # j<i. 
                dis_num = distances_df[distances_df['endpoints']==int(str(j)+str(i))]['distance_filt']
                distances_filtered[i, j] =  np.float32(dis_num)
                distances_filtered[j, i] =  np.float32(dis_num)

                
                dis_num2 = distances_df[distances_df['endpoints']==int(str(j)+str(i))]['distance_gt']
                distances_gt[i, j] =  np.float32(dis_num2)
                distances_gt[j, i] =  np.float32(dis_num2)
        
        # re-order the sensor index
        distances_filtered = distances_filtered[np.ix_(new_order, new_order)]
        distances_gt = distances_gt[np.ix_(new_order, new_order)]

        # dict saves for every sequence the two distance matrices
        uwb_dict[str(seq_id)]= {"dis_fil": distances_filtered, "dis_gt": distances_gt}

    np.savez(new_uwb, **uwb_dict)


def correct_rot_static(rot):
    """
    Correct orientations using known static rotations.
    This implements the SMPL format of y left x forward z up.

    Implements:
        R_x^corr(t) = R_x_w(t) * R_static
    """
    rot = rot.clone() if isinstance(rot, torch.Tensor) else torch.tensor(rot, dtype=torch.float32)
    N, S = rot.shape[:2]
    id = torch.eye(3, dtype=torch.float32)
    R0 = torch.tensor([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1.0]
    ], dtype=torch.float32)
    R2 = torch.tensor([
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0.0]
    ], dtype=torch.float32)
    R1 = torch.tensor([
        [0, 0, -1],
        [-1, 0, 0],
        [0, 1, 0.0]
    ], dtype=torch.float32)
    R4 = torch.tensor([
        [0, 0, 1],
        [0, -1, 0],
        [1, 0, 0.0]
    ], dtype=torch.float32)
    R5 = torch.tensor([
        [0, 0, -1],
        [0, -1, 0],
        [-1, 0, 0.0]
    ], dtype=torch.float32)

    if settings.S == 6:
        R = [R1, R2, R4, R5, R0, R0]  # 1 2 4 5 3 0; 0==3
    else:
        raise NotImplementedError("You need to set the static rotations for all sensors.")

    for n in range(N):
        for s in range(S):
            rot[n, s] = rot[n, s] @ R[s].numpy()

    return rot.numpy()


def correct_rot_with_vertex(rot, R_v_world, frame):
    """
    Correct orientations using vertex-orientation calibration, 
    given one frame where the calibration should take place.

    Implements:
        vertex_ori = rot_world * vertex_offset
        approximated vertex_offset = rot(frame)^T * vertex_ori(frame)
        This works for both sensor and rb orientations, assuming sensor axes and rb axes are aligned.
        (so R_rb_sensor = Id)

        Given A={RB, S}
        R_V^W(t) = R_A^W(t) * R_V^A
        where R_V^A is approximated as R_V^A 0 = (R_A^W(frame))^T * R_V^W(frame)

    Args:
        rot: ndarray or tensor (N,S,4) quaternions OR (N,S,3,3) rotation matrices, in world frame.
        R_v_world: (S,3,3) rotation matrices for R_v_w extracted at the calibration frame.
        frame: int, calibration frame index (T-pose or any chosen reference frame).

    Returns:
        rot_corrected: (N,S,3,3) corrected orientations, numpy
    """

    # convert opt_rot_wo to rotation matrices 
    if isinstance(rot, np.ndarray):
        rot_t = torch.tensor(rot, dtype=torch.float32)
    else:
        rot_t = rot.clone()

    N, S = rot_t.shape[0], rot_t.shape[1]

    # If quaternion convert
    if rot_t.shape[-1] == 4:
        rot_mat = art.math.quaternion_to_rotation_matrix(
            rot_t.reshape(-1, 4)
        ).view(N, S, 3, 3)
    else:
        rot_mat = rot_t

    #  convert vertex ori to tensor 
    if not isinstance(R_v_world, torch.Tensor):
        R_v_world = torch.tensor(R_v_world, dtype=torch.float32)

    # at calibration frame: compute per-sensor R_v_rb 
    rot_mat_frame = rot_mat[frame]          # (S,3,3)

    # R_v_a = (rot_frame)^T @ (R_v_w_frame)
    R_v_a = torch.zeros(S, 3, 3)
    for s in range(S):
        R_v_a[s] = rot_mat_frame[s].transpose(0, 1) @ R_v_world[s]

    # apply correction to all frames 
    rot_corrected = torch.zeros_like(rot_mat)
    for t in range(N):
        for s in range(S):
            rot_corrected[t, s] = rot_mat[t, s] @ R_v_a[s]

    return rot_corrected.numpy()

def get_vertex_ori(pose_wo, tran_wo, betas, tpose, vertices, device=None):
    """
    Compute per-vertex rotation matrices in OptiTrack world for the specified vertices
    by calling the underlying SMPL/SMPL-H model with `compute_rotations=True` and
    using the returned `vert_rot` field.

    Args:
        pose_wo: (N, 72) SMPL pose sequence in OptiTrack world (axis-angle, root+body).
        tran_wo: (N, 3) SMPL translations in OptiTrack world.
        betas:   SMPL shape parameters (10 or 300 dims, list/np/torch).
        tpose:   Integer frame index at which to evaluate the vertex orientations
                 (typically the T-pose frame in OptiTrack world).
        vertices: 1D iterable / tensor of vertex indices for which to return orientations.
        device:  Torch device. If None, uses `CONFIG.device`.

    Returns:
        R_v_w: (S, 3, 3) numpy array with rotation matrices of the requested vertices
               in OptiTrack world, where S == len(vertices).
    """
    if device is None:
        device = get_device()

    if isinstance(pose_wo, torch.Tensor):
        n_frames = pose_wo.shape[0]
    else:
        n_frames = np.asarray(pose_wo).shape[0]
    if tpose >= n_frames:
        raise ValueError(f"tpose index {tpose} out of range for sequence length {n_frames}")

    # prepare
    if isinstance(pose_wo, torch.Tensor):
        pose_t = pose_wo[tpose:tpose + 1].to(device=device, dtype=torch.float32)
    else:
        pose_np = np.asarray(pose_wo, dtype=np.float32)
        pose_t = torch.from_numpy(pose_np[tpose:tpose + 1]).to(device)

    pose_t = pose_t[:, :72]

    if isinstance(tran_wo, torch.Tensor):
        tran_t = tran_wo[tpose:tpose + 1].to(device=device, dtype=torch.float32)
    else:
        tran_np = np.asarray(tran_wo, dtype=np.float32)
        tran_t = torch.from_numpy(tran_np[tpose:tpose + 1]).to(device)

    betas_exp = betas

    if isinstance(vertices, torch.Tensor):
        vert_idx = vertices.detach().cpu().numpy().astype(np.int64)
    else:
        vert_idx = np.asarray(vertices, dtype=np.int64)
    if vert_idx.ndim != 1:
        raise ValueError(f"vertices must be 1D indices, got shape {vert_idx.shape}")


    # create SMPL model
    print("Creating SMPL model for vertex orientation computation ...")

    smpl_bm = smplx.SMPLLayer(
        model_path=paths.smpl_pkl_file_raw,
        model_type="smpl",
        gender=settings.gender,
        num_betas=betas_exp.shape[1],
        use_pca=False,
        flat_hand_mean=True,
    ).to(device)
    smpl_bm.eval()

    with torch.no_grad():
        R_root = M.axis_angle_to_rotation_matrix(pose_t[:, :3]).to(device)              # (1,3,3)
        R_body = M.axis_angle_to_rotation_matrix(pose_t[:, 3:]).view(1, 23, 3, 3).to(device)              # (1,69) -> (1*23,3,3)

        smpl_output = smpl_bm.forward(
            body_pose=R_body,
            betas=betas_exp,                # (N, 10) already repeated above
            transl=tran_t,                  # (N, 3)
            global_orient=R_root,
            compute_rotations=True,
        )

        # smpl_output.vert_rot expected to be (1, V, 3, 3)
        if not hasattr(smpl_output, "vert_rot"):
            raise AttributeError(
                "SMPL model output has no attribute 'vert_rot'. "
                "Ensure your smplx version and model_type support "
                "`compute_rotations=True` and expose per-vertex rotations "
                "See Readme for more information."
            )

        if smpl_output.vert_rot is None:
            raise ValueError(
                "SMPL model output 'vert_rot' is None. Probably wrong smplx version/implementation"
            )

        vert_rot = smpl_output.vert_rot[0]   # (V,3,3) for this frame
        R_v_w = vert_rot[vert_idx]           # (S,3,3)

    return R_v_w.detach().cpu()


def get_vertex_ori_sequence(
    pose_wo,
    tran_wo,
    betas,
    start_idx,
    end_idx,
    vertices,
    device=None,
    chunk_size: int = 2000,
):
    """
    GPU-batched + chunked per-vertex orientation computation over a frame sequence.

    This is the evaluation-time analogue of the root / limb chunked optimizers:
    - Fully batched on GPU per chunk
    - Chunked over time to avoid OOM
    - Numerically identical to single-batch execution

    Args:
        pose_wo:   (N,72) SMPL pose sequence
        tran_wo:   (N,3)  SMPL translation sequence
        betas:     SMPL shape parameters
        start_idx: first frame index (inclusive)
        end_idx:   last frame index (exclusive)
        vertices:  1D iterable of vertex indices
        device:    torch device
        chunk_size: number of frames per GPU batch

    Returns:
        R_v_w_all: (T, S, 3, 3) rotation matrices
    """
    if device is None:
        device = get_device()

    # ---------------- Sanity checks ----------------
    if start_idx < 0 or end_idx <= start_idx:
        raise ValueError(f"Invalid range: {start_idx}:{end_idx}")

    if isinstance(pose_wo, torch.Tensor):
        n_frames = pose_wo.shape[0]
    else:
        n_frames = np.asarray(pose_wo).shape[0]

    if end_idx > n_frames:
        raise ValueError(f"Range end {end_idx} exceeds sequence length {n_frames}")

    # ---------------- Prepare inputs ----------------
    if isinstance(vertices, torch.Tensor):
        vert_idx = vertices.detach().cpu().numpy().astype(np.int64)
    else:
        vert_idx = np.asarray(vertices, dtype=np.int64)

    if vert_idx.ndim != 1:
        raise ValueError(f"vertices must be 1D indices, got {vert_idx.shape}")

    T_total = end_idx - start_idx
    S = len(vert_idx)

    # Output buffer on CPU (evaluation‑time safe)
    R_v_w_all = np.zeros((T_total, S, 3, 3), dtype=np.float32)

    # Expand betas once
    betas_exp = betas

    # ---------------- Load SMPL model once ----------------
    smpl_bm = smplx.SMPLLayer(
        model_path=paths.smpl_pkl_file_raw,
        model_type="smpl",
        gender=settings.gender,
        num_betas=betas_exp.shape[1],
        use_pca=False,
        flat_hand_mean=True,
    ).to(device)
    smpl_bm.eval()

    # ---------------- Chunked processing ----------------
    out_ptr = 0
    t = start_idx

    while t < end_idx:
        t_end = min(t + chunk_size, end_idx)
        B = t_end - t

        # Slice pose / translation
        if isinstance(pose_wo, torch.Tensor):
            pose_t = pose_wo[t:t_end].to(device=device, dtype=torch.float32)
        else:
            pose_t = torch.tensor(
                np.asarray(pose_wo[t:t_end], dtype=np.float32),
                device=device,
            )

        if isinstance(tran_wo, torch.Tensor):
            tran_t = tran_wo[t:t_end].to(device=device, dtype=torch.float32)
        else:
            tran_t = torch.tensor(
                np.asarray(tran_wo[t:t_end], dtype=np.float32),
                device=device,
            )

        betas_chunk = betas_exp.repeat(B, 1)

        with torch.no_grad():
            # Root + body rotations
            R_root = M.axis_angle_to_rotation_matrix(pose_t[:, :3])          # (B,3,3)
            R_body = M.axis_angle_to_rotation_matrix(
                pose_t[:, 3:].contiguous()
            ).view(B, 23, 3, 3)

            smpl_out = smpl_bm.forward(
                body_pose=R_body,
                betas=betas_chunk,
                transl=tran_t,
                global_orient=R_root,
                compute_rotations=True,
            )

            vert_rot = smpl_out.vert_rot[:, vert_idx]   # (B,S,3,3)

        R_v_w_all[out_ptr:out_ptr + B] = vert_rot.detach().cpu().numpy()

        out_ptr += B
        t = t_end

        # Free GPU memory early
        del pose_t, tran_t, R_root, R_body, smpl_out, vert_rot
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return R_v_w_all

def estimate_ground_height(tran, pose, betas, calib_front, calib_back, axis: int = 1):
    """
    Estimate ground height using SMPL mesh minimum vertex height.
    Computes the minimum vertex position along the specified axis for each frame in the calibration window,
    then takes the average of these minima as the ground height.

    Returns:
        ground_height: float, average of minimum vertex values along the chosen axis over calibration frames.
    """
    device = get_device()
    if not isinstance(tran, torch.Tensor):
        tran_t = torch.tensor(tran, dtype=torch.float32, device=device)
    else:
        tran_t = tran.to(device=device, dtype=torch.float32)
    if not isinstance(pose, torch.Tensor):
        pose_t = torch.tensor(pose, dtype=torch.float32, device=device)
    else:
        pose_t = pose.to(device=device, dtype=torch.float32)

    beta_t = betas
    if not isinstance(beta_t, torch.Tensor):
        beta_t = torch.tensor(np.asarray(beta_t), dtype=torch.float32, device=device)
    else:
        beta_t = beta_t.to(device=device, dtype=torch.float32)
    if beta_t.ndim == 1:
        beta_t = beta_t.view(1, -1)
    betas_t = beta_t[:, :10]

    min_vertex_vals = []
    for i in range(calib_front, calib_back):
        poses_body = pose_t[i:i+1, 3:].to(device)
        poses_root = pose_t[i:i+1, :3].to(device)
        trans_i = tran_t[i:i+1].to(device)
        with torch.no_grad():
            verts_i, _joints_i = smpl_layer.fk(
                poses_body=poses_body,
                betas=betas_t,
                poses_root=poses_root,
                trans=trans_i,
            )
            min_val = verts_i[..., axis].min().item()
            min_vertex_vals.append(min_val)

    ground_height = float(np.mean(min_vertex_vals))
    print(f"Estimated ground height (axis {axis}) from avg(min vertex height):", ground_height)
    return ground_height


def optimize_root_translation_single_frame(
    pose,
    tran,
    opt_pos,
    betas,
    num_iters=50,
    lr=1e-2,
    verbose=False,
    smooth_weight: float = 0.0,
    anchor=None,
    anchor_weight: float = 0.0,
    vertex_mask=None,
):
    """
    Batched GPU-optimized root rotation + translation optimization.
    Operates on a batch of frames simultaneously.

    Args:
        pose: (B,72)
        tran: (B,3)
        opt_pos: (B,S,3)
        smooth_weight: temporal smoothness weight inside the batch (penalizes frame-to-frame deltas)
        anchor: optional (theta0, T0) tensors/arrays anchoring the first frame to the previous chunk's last state
        anchor_weight: weight for the anchor term

    Returns:
        pose_out: (B,72) with optimized root axis-angle (first 3 dims)
        T_out: (B,3) optimized translation
    """
    device = get_device()

    pose = to_tensor(pose, device=device)
    tran = to_tensor(tran, device=device)
    opt_pos = to_tensor(opt_pos, device=device)

    B = pose.shape[0]

    theta_root = pose[:, :3].clone().detach().requires_grad_(True)
    pose_body = pose[:, 3:].clone().detach()
    T = tran.clone().detach().requires_grad_(True)

    optimizer = torch.optim.Adam([theta_root, T], lr=lr)

    # Optional anchor to previous chunk
    if anchor is not None:
        theta0, T0 = anchor
        theta0 = to_tensor(theta0, device=device).view(1, 3)
        T0 = to_tensor(T0, device=device).view(1, 3)
    else:
        theta0, T0 = None, None

    for it in range(num_iters):
        optimizer.zero_grad(set_to_none=True)

        verts, _ = smpl_layer.fk(
            poses_body=pose_body,
            betas=betas,
            poses_root=theta_root,
            trans=T,
        )

        verts_sel = verts[:, new_vi_mask]  # (B,S,3)
        if vertex_mask is not None:
            data_loss = masked_l2_loss(verts_sel, opt_pos, vertex_mask)
        else:
            diff = verts_sel - opt_pos
            data_loss = torch.mean(torch.sum(diff * diff, dim=-1))

        loss = data_loss

        # Temporal smoothness within the chunk (helps avoid jitter)
        if smooth_weight > 0.0 and B > 1:
            d_theta = theta_root[1:] - theta_root[:-1]
            d_T = T[1:] - T[:-1]
            smooth_loss = (d_theta.pow(2).mean() + d_T.pow(2).mean())
            loss = loss + smooth_weight * smooth_loss

        # Anchor the first frame of this chunk to the previous chunk's last state
        if anchor_weight > 0.0 and theta0 is not None and T0 is not None:
            anchor_loss = (theta_root[:1] - theta0).pow(2).mean() + (T[:1] - T0).pow(2).mean()
            loss = loss + anchor_weight * anchor_loss

        if verbose and (it % 10 == 0 or it == num_iters - 1):
            msg = f"[Root IK batch] iter {it:03d} loss={loss.item():.6f} data={data_loss.item():.6f}"
            if smooth_weight > 0.0 and B > 1:
                msg += f" smooth_w={smooth_weight}"
            if anchor_weight > 0.0 and theta0 is not None:
                msg += f" anchor_w={anchor_weight}"
            print(msg)

        loss.backward()
        optimizer.step()

    pose_out = pose.clone()
    pose_out[:, :3] = theta_root.detach()

    return pose_out, T.detach()

def optimize_root_translation_sequence(
    pose,
    tran,
    opt_pos,
    betas,
    frame_indices=None,
    num_iters=50,
    lr=1e-2,
    verbose=False,
    chunk_size: int = 2000,
    overlap: int = 128,
    smooth_weight: float = 0.0,
    anchor_weight: float = 0.0,
    vertex_mask=None,
):
    """
    Root optimization over a (potentially long) sequence.

    If `frame_indices` is provided, it optimizes exactly those frames in one batch (assumed manageable).
    If `frame_indices` is None, it runs chunked optimization over the whole sequence to avoid CUDA OOM,
    with optional overlap + anchor to prevent boundary jumps.

    Args:
        chunk_size: number of frames per chunk.
        overlap: number of frames overlap between consecutive chunks.
        smooth_weight: temporal smoothness weight *within* each chunk.
        anchor_weight: anchor weight to tie the first frame of a chunk to the last frame of previous chunk.

    Returns:
        pose_out_np, tran_out_np (both numpy)
    """
    device = get_device()

    pose_t = to_tensor(pose, device=device)
    tran_t = to_tensor(tran, device=device)
    opt_pos_t = to_tensor(opt_pos, device=device)

    # If a specific subset is requested, do it in one batch (user-controlled).
    if frame_indices is not None:
        idx = torch.tensor(list(frame_indices), device=device)
        pose_batch = pose_t[idx]
        tran_batch = tran_t[idx]
        opt_pos_batch = opt_pos_t[idx]

        pose_opt_batch, tran_opt_batch = optimize_root_translation_single_frame(
            pose_batch,
            tran_batch,
            opt_pos_batch,
            betas,
            num_iters=num_iters,
            lr=lr,
            verbose=verbose,
            smooth_weight=smooth_weight,
            anchor=None,
            anchor_weight=0.0,
            vertex_mask=vertex_mask,
        )

        pose_t[idx, :3] = pose_opt_batch[:, :3]
        tran_t[idx] = tran_opt_batch

        return pose_t.detach().cpu().numpy(), tran_t.detach().cpu().numpy()

    # Otherwise: chunked full-sequence optimization
    N = pose_t.shape[0]
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    # Keep everything on GPU while iterating, but only optimize one chunk at a time.
    prev_theta_last = None
    prev_T_last = None

    start = 0
    while start < N:
        end = min(start + chunk_size, N)

        # Expand chunk with left-overlap (context) except for first chunk
        left = max(0, start - overlap)
        right = end

        pose_chunk = pose_t[left:right]
        tran_chunk = tran_t[left:right]
        opt_pos_chunk = opt_pos_t[left:right]

        # Anchor: tie the FIRST frame of the *non-overlapped* part to the previous chunk's last state
        # We anchor at index (start-left) in the chunk.
        anchor = None
        if prev_theta_last is not None and prev_T_last is not None:
            # anchor to previous last state
            anchor = (prev_theta_last, prev_T_last)

        # Run optimization for the whole chunk (including overlap). Smoothness helps inside the chunk.
        pose_opt_chunk, tran_opt_chunk = optimize_root_translation_single_frame(
            pose_chunk,
            tran_chunk,
            opt_pos_chunk,
            betas,
            num_iters=num_iters,
            lr=lr,
            verbose=verbose,
            smooth_weight=smooth_weight,
            # anchor to previous last state only if we have one
            anchor=anchor,
            anchor_weight=anchor_weight,
            vertex_mask=vertex_mask,
        )

        # Write back ONLY the non-overlap region [start:end)
        write_start_in_chunk = start - left
        write_end_in_chunk = write_start_in_chunk + (end - start)

        pose_t[start:end, :3] = pose_opt_chunk[write_start_in_chunk:write_end_in_chunk, :3]
        tran_t[start:end] = tran_opt_chunk[write_start_in_chunk:write_end_in_chunk]

        # Update previous states from the last written frame (end-1)
        prev_theta_last = pose_t[end - 1, :3].detach()
        prev_T_last = tran_t[end - 1].detach()

        # Move to next chunk
        start = end

        # Encourage freeing temporary graphs/caches
        del pose_chunk, tran_chunk, opt_pos_chunk, pose_opt_chunk, tran_opt_chunk
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return pose_t.detach().cpu().numpy(), tran_t.detach().cpu().numpy()


def root_optimization_ik(pose, tran, opt_pos, beta, save_file, frames=None, flush_root=False, verbose=False, vertex_mask=None): 
    root_transforms_file = os.path.join(save_file, 'root_transformations.npz')

    if os.path.exists(root_transforms_file) and not flush_root:
        root_data = np.load(root_transforms_file)
        cached_rot = root_data['root_rotation']
        cached_tran = root_data['root_translation']

        cached_len = cached_rot.shape[0]

        print(f"Loading existing root transformations ({cached_len} frames)")

        # recompute
        if frames is not None and cached_len < frames:
            print(
                f"Cached root transformations too short: "
                f"cached={cached_len}, required={frames}. Recomputing."
            )
        else:
            # Use cached only
            pose[:cached_len, :3] = cached_rot
            tran[:cached_len] = cached_tran
            return pose, tran
    else:
        # Optimize root transformations
        print("Optimizing root rotation and translation to fit OptiTrack vertices ...")
        pose, tran = optimize_root_translation_sequence(
            pose=pose,
            tran=tran,
            opt_pos=opt_pos,  # (N,S,3), same order as new_vi_mask mapping
            betas=beta,
            frame_indices=range(frames) if frames is not None else None,
            num_iters=50,
            lr=1e-2,
            verbose=verbose,
            # Chunking parameters (prevents OOM for long sequences)
            chunk_size=2000,
            overlap=128,
            # Smoothness/anchor reduce boundary jumps between chunks
            smooth_weight=1e-3,
            anchor_weight=1e-2,
            vertex_mask=vertex_mask,
        )
        
        if isinstance(pose, torch.Tensor):
            pose = pose.numpy()
        if isinstance(tran, torch.Tensor):
            tran = tran.numpy()
        
        # Save optimized root transformations
        print(f"Saving root transformations ({frames if frames is not None else pose.shape[0]} frames) to {root_transforms_file}")
        np.savez(
            root_transforms_file,
            root_rotation=pose[:, :3],      # Only root axis-angle (3,)
            root_translation=tran,          # Translation (N, 3)
        )
        print("Saved optimized root transformations.")
        return pose, tran

def optimize_limb_pose_single_frame(
    pose,
    tran,
    opt_pos,
    betas,
    joint_ids,
    num_iters=40,
    lr=1e-2,
    verbose=False,
    prev_pose=None,
    vertex_mask=None,
):
    """
    Batched GPU limb optimization.
    pose: (B,72)
    """
    device = get_device()

    pose = to_tensor(pose, device=device)
    tran = to_tensor(tran, device=device)
    opt_pos = to_tensor(opt_pos, device=device)

    B = pose.shape[0]

    pose_root = pose[:, :3].detach()
    pose_body = pose[:, 3:].clone().detach()

    limb_params = []
    limb_slices = []
    for jid in joint_ids:
        sl = slice(jid * 3, jid * 3 + 3)
        limb = pose_body[:, sl].clone().detach().requires_grad_(True)
        limb_params.append(limb)
        limb_slices.append(sl)

    optimizer = torch.optim.Adam(limb_params, lr=lr)

    # Optional anchor to previous chunk for continuity
    if prev_pose is not None:
        prev_pose = to_tensor(prev_pose, device=device)
        prev_body = prev_pose[:, 3:].clone().detach()
        prev_body0 = prev_body[:1]  # first frame anchor
    else:
        prev_body0 = None

    smooth_weight = 1e-3  # default; can be overridden by passing a float in prev_pose as tuple in future
    anchor_weight = 1e-2

    for it in range(num_iters):
        optimizer.zero_grad(set_to_none=True)

        pose_body_tmp = pose_body.clone()
        for limb, sl in zip(limb_params, limb_slices):
            pose_body_tmp[:, sl] = limb

        verts, _ = smpl_layer.fk(
            poses_body=pose_body_tmp,
            betas=betas,
            poses_root=pose_root,
            trans=tran,
        )

        verts_sel = verts[:, new_vi_mask]
        if vertex_mask is not None:
            pos_loss = masked_l2_loss(verts_sel, opt_pos, vertex_mask)
        else:
            diff = verts_sel - opt_pos
            pos_loss = torch.mean(torch.sum(diff * diff, dim=-1))

        loss = pos_loss

        # Temporal smoothness within chunk over the optimized joints
        if smooth_weight > 0.0 and B > 1:
            smooth_acc = 0.0
            for limb in limb_params:
                smooth_acc = smooth_acc + (limb[1:] - limb[:-1]).pow(2).mean()
            loss = loss + smooth_weight * smooth_acc

        # Anchor first frame to previous chunk's last pose (for the optimized joints)
        if prev_body0 is not None and anchor_weight > 0.0:
            anchor_acc = 0.0
            for limb, sl in zip(limb_params, limb_slices):
                anchor_acc = anchor_acc + (limb[:1] - prev_body0[:, sl]).pow(2).mean()
            loss = loss + anchor_weight * anchor_acc

        loss.backward()
        optimizer.step()

        if verbose and (it % 10 == 0 or it == num_iters - 1):
            print(f"[Limb IK batch] iter {it:03d} loss={loss.item():.6f} pos={pos_loss.item():.6f}")

    pose_out = pose.clone()
    pose_body_out = pose_body.clone()
    for limb, sl in zip(limb_params, limb_slices):
        pose_body_out[:, sl] = limb.detach()

    pose_out[:, 3:] = pose_body_out
    return pose_out.detach().cpu().numpy()


def optimize_limb_pose_sequence(
    pose,
    tran,
    opt_pos,
    betas,
    save_file,
    joint_ids,
    frame_indices=None,
    num_iters=40,
    lr=1e-2,
    flush_limb=False,
    verbose=False,
    vertex_mask=None,
):
    """
    Fully batched GPU limb optimization.
    """
    limb_transforms_file = os.path.join(save_file, 'limb_poses.npz')

    if os.path.exists(limb_transforms_file) and not flush_limb:
        data = np.load(limb_transforms_file)
        cached_pose = data['limb_pose']

        cached_len = cached_pose.shape[0]

        print(f"Loading existing limb poses ({cached_len} frames)")

        # Only recompute if cache is shorter than what is required
        if frame_indices is not None:
            required_len = len(list(frame_indices))
        else:
            required_len = pose.shape[0]

        if cached_len < required_len:
            # recompute
            print(
                f"Cached limb poses too short: "
                f"cached={cached_len}, required={required_len}. Recomputing."
            )
        else:
            # save
            pose[:cached_len, 3:] = cached_pose
            return pose

    device = get_device()

    pose_t = to_tensor(pose, device=device)
    tran_t = to_tensor(tran, device=device)
    opt_pos_t = to_tensor(opt_pos, device=device)

    # If a specific subset is requested, do it in one batch.
    if frame_indices is not None:
        idx = torch.tensor(list(frame_indices), device=device)
        pose_batch = pose_t[idx]
        tran_batch = tran_t[idx]
        opt_pos_batch = opt_pos_t[idx]

        pose_opt_batch = optimize_limb_pose_single_frame(
            pose_batch,
            tran_batch,
            opt_pos_batch,
            betas,
            joint_ids,
            num_iters=num_iters,
            lr=lr,
            verbose=verbose,
            prev_pose=None,
            vertex_mask=vertex_mask,
        )

        pose_t[idx, 3:] = torch.tensor(pose_opt_batch[:, 3:], device=device)

    else:
        # Chunked full-sequence limb optimization to avoid OOM + reduce boundary jumps.
        chunk_size = 2000
        overlap = 128
        if overlap >= chunk_size:
            raise ValueError("overlap must be < chunk_size")

        N = pose_t.shape[0]
        prev_last_pose = None

        start = 0
        while start < N:
            end = min(start + chunk_size, N)

            left = max(0, start - overlap)
            right = end

            pose_chunk = pose_t[left:right]
            tran_chunk = tran_t[left:right]
            opt_pos_chunk = opt_pos_t[left:right]

            pose_opt_chunk = optimize_limb_pose_single_frame(
                pose_chunk,
                tran_chunk,
                opt_pos_chunk,
                betas,
                joint_ids,
                num_iters=num_iters,
                lr=lr,
                verbose=verbose,
                prev_pose=prev_last_pose,
                vertex_mask=vertex_mask,
            )

            write_start_in_chunk = start - left
            write_end_in_chunk = write_start_in_chunk + (end - start)

            pose_t[start:end, 3:] = torch.tensor(
                pose_opt_chunk[write_start_in_chunk:write_end_in_chunk, 3:],
                device=device,
                dtype=torch.float32,
            )

            # carry last pose for next chunk anchoring
            prev_last_pose = pose_t[end - 1 : end].detach()

            start = end

            del pose_chunk, tran_chunk, opt_pos_chunk, pose_opt_chunk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Saving limb poses ({frame_indices if frame_indices is not None else pose_t.shape[0]} frames) to {limb_transforms_file}")
    np.savez(limb_transforms_file, limb_pose=pose_t[:, 3:].detach().cpu().numpy())
    return pose_t.detach().cpu().numpy()

def rotation_error_deg(R1, R2):
    """
    Compute geodesic angle in degrees between rotation matrices using SciPy.
    Supports single (3x3) or batched [...,3,3] rotations.
    """

    if not isinstance(R1, torch.Tensor): R1 = torch.tensor(R1, dtype=torch.float32)
    if not isinstance(R2, torch.Tensor): R2 = torch.tensor(R2, dtype=torch.float32)

    # reshape to batch of Nx3x3
    R1_flat = R1.reshape(-1,3,3).cpu().numpy()
    R2_flat = R2.reshape(-1,3,3).cpu().numpy()

    angles = []
    for A, B in zip(R1_flat, R2_flat):
        rel = R.from_matrix(A).inv() * R.from_matrix(B)
        angles.append(rel.magnitude() * 180/3.141592653589793)

    angles = torch.tensor(angles, dtype=torch.float32)
    return angles.view(R1.shape[:-2])


def get_tpose_error(
    est,
    ref,
    tpose_frame: int,
    new_order,
    path,
    name_est: str = "OptiTrack",
    name_ref: str = "SMPL-Vertex",
):
    """
    Compute per-sensor orientation error at a single frame (T-pose).

    Args:
        est: [T,S,3,3] or [T,S,4] estimated rotations
        ref: [T,S,3,3] or [T,S,4] reference rotations
        tpose_frame: int, frame index of the T-pose
        new_order: list of sensor IDs (for reporting)
        path: output directory
        name_est: identifier for estimated rotations
        name_ref: identifier for reference rotations

    Saves:
        CSV file `tpose_error_<name_est>_<name_ref>.csv`
        with columns: sensor, error_deg
    """

    # Convert to tensors
    est_t = torch.tensor(est, dtype=torch.float32) if not isinstance(est, torch.Tensor) else est.clone()
    ref_t = torch.tensor(ref, dtype=torch.float32) if not isinstance(ref, torch.Tensor) else ref.clone()

    # Convert quaternions to rotation matrices if needed
    if est_t.ndim == 3 and est_t.shape[-1] == 4:
        est_t = art.math.quaternion_to_rotation_matrix(
            est_t.reshape(-1, 4)
        ).view(est.shape[0], est.shape[1], 3, 3)

    if ref_t.ndim == 3 and ref_t.shape[-1] == 4:
        ref_t = art.math.quaternion_to_rotation_matrix(
            ref_t.reshape(-1, 4)
        ).view(ref.shape[0], ref.shape[1], 3, 3)

    if est_t.shape != ref_t.shape:
        raise ValueError(f"est and ref must have same shape, got {est_t.shape} vs {ref_t.shape}")

    T, S = est_t.shape[:2]

    # Extract T-pose frame
    est_tp = est_t[tpose_frame]  # (S,3,3)
    ref_tp = ref_t[tpose_frame]  # (S,3,3)

    # Compute per-sensor geodesic error (deg)
    err_deg = rotation_error_deg(ref_tp, est_tp)  # (S,)

    print(f"\n=== T-POSE ORIENTATION ERROR ({name_est} vs {name_ref}) ===")
    rows = []
    for s in range(S):
        sensor_id = new_order[s] if new_order is not None else s
        val = float(err_deg[s].item())
        print(f"Sensor {sensor_id}: {val:.3f} deg")
        rows.append({
            "sensor": int(sensor_id),
            "error_deg": val,
        })
    print("===============================================\n")

    # Save CSV
    os.makedirs(path, exist_ok=True)
    out_file = os.path.join(path, f"tpose_error_{name_est}_{name_ref}.csv")
    pd.DataFrame(rows).to_csv(out_file, index=False)

    print(f"T-pose orientation error saved to {out_file}")

def to_numpy(x):
    """
    Convert input to a clean numpy array.

    Handles:
    - torch.Tensor (CPU or GPU, with grad or without)
    - numpy arrays (returned as-is or copied)
    - lists / tuples
    - None (returned as None)

    Always returns:
    - np.ndarray or None
    """

    if x is None:
        return None

    # Torch tensor - numpy
    if isinstance(x, torch.Tensor):
        # detach from graph, move to CPU if needed
        return x.detach().cpu().numpy()

    # Already numpy
    if isinstance(x, np.ndarray):
        return x

    # Lists / tuples -> numpy
    if isinstance(x, (list, tuple)):
        return np.asarray(x)

    # Fallback (e.g. scalar)
    try:
        return np.asarray(x)
    except Exception as e:
        raise TypeError(
            f"to_numpy: Unsupported type {type(x)}"
        ) from e

def get_jerk(pose, tran, betas, fps: float = 60.0, reduce: str = "mean"):
    """
    Compute true motion jerk (third derivative of position) from an SMPL sequence
    using chunked FK to avoid Out of memory.

    Args:
        pose:  (T,72)
        tran:  (T,3)
        betas: (1,10)
        fps:   frames per second
        reduce: "mean", "sum", or "none"
    """
    device = get_device()

    pose_t = to_tensor(pose, device=device)
    tran_t = to_tensor(tran, device=device)

    T = pose_t.shape[0]
    if T < 4:
        raise ValueError("Need at least 4 frames to compute jerk")

    chunk_size = 2000
    f3 = fps ** 3

    jerk_chunks = []

    with torch.no_grad():
        start = 0
        while start < T - 3:
            end = min(start + chunk_size, T)

            # We need +3 frames for third finite difference
            end_ext = min(end + 3, T)

            pose_chunk = pose_t[start:end_ext]
            tran_chunk = tran_t[start:end_ext]

            # FK only on the chunk
            _, joints, _ = FK(tran_chunk, pose_chunk, betas)
            # joints: (B, J, 3)

            if joints.shape[0] < 4:
                break

            jerk_vec = (
                joints[3:]
                - 3.0 * joints[2:-1]
                + 3.0 * joints[1:-2]
                - joints[:-3]
            ) * f3  # (B-3, J, 3)

            jerk_mag = torch.linalg.norm(jerk_vec, dim=-1)  # (B-3, J)

            # Only keep jerk that belongs to [start:end)
            valid_len = min(end - start, jerk_mag.shape[0])
            jerk_chunks.append(jerk_mag[:valid_len].detach().cpu())

            start = end

            del pose_chunk, tran_chunk, joints, jerk_vec, jerk_mag
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    jerk_all = torch.cat(jerk_chunks, dim=0)  # (T-3, J)

    if reduce == "mean":
        return jerk_all.mean(dim=1)
    elif reduce == "sum":
        return jerk_all.sum(dim=1)
    elif reduce == "none":
        return jerk_all
    else:
        raise ValueError(f"Unknown reduce mode: {reduce}")


def compute_and_save_jitter(
    pose,
    tran,
    betas,
    save_dir,
    name: str,
    fps: float = 60.0,
):
    """
    Wrapper around SMPL jerk computation, reported as jitter.

    Computes true motion jerk from SMPL joints, converts to km/s^3,
    prints summary statistics, and saves to CSV.

    Args:
        pose: (T,72) SMPL pose
        tran: (T,3)  SMPL translation
        betas: (1,10) SMPL shape parameters
        save_dir: output directory
        name: string identifier (e.g. "pre_opt", "post_opt")
        fps: frames per second

    Returns:
        stats: dict with mean/std/max jitter (km/s^3)
    """
    jerk = get_jerk(
        pose=pose,
        tran=tran,
        betas=betas,
        fps=fps,
        reduce="mean",   # mean over joints per frame
    )  # (T-3,)

    # Convert from m/s^3 -> km/s^3
    jitter_km = jerk / 1000.0

    mean_val = jitter_km.mean().item()
    std_val = jitter_km.std().item()
    max_val = jitter_km.max().item()

    print(
        f"[JITTER | {name}] "
        f"mean={mean_val:.6f} km/s^3, "
        f"std={std_val:.6f} km/s^3, "
        f"max={max_val:.6f} km/s^3"
    )

    # Save per-frame jitter
    out_file = os.path.join(save_dir, f"jitter_{name}.csv")
    df = pd.DataFrame({
        "time_s": (torch.arange(len(jitter_km)) / fps).cpu().numpy(),
        "jitter_km_s3": jitter_km.detach().cpu().numpy(),
    })
    df.to_csv(out_file, index=False)

    print(f"Jitter saved to {out_file}")

    return {
        "mean_km_s3": mean_val,
        "std_km_s3": std_val,
        "max_km_s3": max_val,
    }


def get_drift(est, ref, new_order, path, name, offset_frames=60):
    """"
    Compute drift (deg/min) per sensor between estimated and reference rotations.
    Args:
        est: [T,S,3,3] or [T,S,4] estimated rotations (sensors/SMPL)
        ref: [T,S,3,3] or [T,S,4] reference rotations (OptiTrack)
        new_order: list of sensor ids
        path: output directory to save CSV
        name: for logging
        offset_frames: number of frames to skip at start and end (to avoid edges/jump) 

    """
    rot_gt_t = torch.tensor(ref, dtype=torch.float32)
    rot_est_t = torch.tensor(est, dtype=torch.float32)

    # convert quats to rot mats if needed
    if rot_gt_t.ndim == 3 and rot_gt_t.shape[-1] == 4:
        rot_gt_t = art.math.quaternion_to_rotation_matrix(rot_gt_t.reshape(-1,4)).view(ref.shape[0], ref.shape[1], 3, 3)
    if rot_est_t.ndim == 3 and rot_est_t.shape[-1] == 4:
        rot_est_t = art.math.quaternion_to_rotation_matrix(rot_est_t.reshape(-1,4)).view(est.shape[0], est.shape[1], 3, 3)

    N = rot_gt_t.shape[0]
    dt_min = (N / 60.0) / 60.0   # total minutes (60 FPS assumed)

    drift_deg = []
    for s in range(settings.S):
        # relative motion between start and end 
        # Important: is after 1.0s after start and before end to avoid jump 
        Rgt_rel  = rot_gt_t[offset_frames, s].T @ rot_gt_t[-offset_frames, s]
        Rest_rel = rot_est_t[offset_frames, s].T @ rot_est_t[-offset_frames, s]

        err_deg = rotation_error_deg(Rgt_rel, Rest_rel).item()
        drift_deg.append(err_deg)

    drift_deg_per_min = [d / dt_min for d in drift_deg]

    print(f"\n=== DRIFT {name} (deg/min) ===")
    for i, d in enumerate(drift_deg_per_min):
        print(f"Sensor {new_order[i]}: drift = {d:.3f} deg/min")
    print("=======================\n")

    drift_file = os.path.join(path, f"drift_{name}.csv")
    pd.DataFrame([{"device": new_order[i], "drift_deg_per_min": drift_deg_per_min[i]} 
                  for i in range(len(new_order))]).to_csv(
                      drift_file, mode='a' if os.path.exists(drift_file) else 'w', header=not os.path.exists(drift_file), index=False)

    print(f"Drift saved to {drift_file}")
    

def rotation_to_ypr(R):
    """
    Convert a batch of rotation matrices R[...,3,3] to yaw/pitch/roll (ZYX).
    Returns angles in degrees.
    """
    # ZYX decomposition
    # yaw (around Z)
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])

    # pitch (around Y)
    # clamp to avoid numerical issues
    pitch = torch.asin(torch.clamp(-R[..., 2, 0], -1.0, 1.0))

    # roll (around X)
    roll = torch.atan2(R[..., 2, 1], R[..., 2, 2])

    return torch.stack([
        yaw * 180.0 / torch.pi,
        pitch * 180.0 / torch.pi,
        roll * 180.0 / torch.pi,
    ], dim=-1)   # shape [..., 3]


def drift_ypr_per_min_per_sensor(rot_ref, rot_est, times):
    """
    Compute yaw/pitch/roll drift per minute for each sensor.

    Args:
        rot_ref: [T, S, 3, 3] reference rotations (e.g. OptiTrack)
        rot_est: [T, S, 3, 3] estimated rotations (e.g. sensors / SMPL)
        times:   [T] in seconds

    Returns:
        drift: [S, 3] tensor with (yaw_drift, pitch_drift, roll_drift) in deg/min per sensor.
               Yaw/pitch/roll are in ZYX convention.
    """
    if rot_ref.ndim == 3 and rot_ref.shape[-1] == 4:
        rot_ref = art.math.quaternion_to_rotation_matrix(
            rot_ref.reshape(-1,4)
        ).view(rot_ref.shape[0], rot_ref.shape[1], 3, 3)

    if rot_est.ndim == 3 and rot_est.shape[-1] == 4:
        rot_est = art.math.quaternion_to_rotation_matrix(
            rot_est.reshape(-1,4)
        ).view(rot_est.shape[0], rot_est.shape[1], 3, 3)

    assert rot_ref.shape == rot_est.shape, "rot_ref and rot_est must have the same shape"
    T, S, _, _ = rot_ref.shape

    # Ensure times is a tensor on the correct device
    if not isinstance(times, torch.Tensor):
        t = torch.tensor(times, dtype=rot_ref.dtype, device=rot_ref.device)
    else:
        t = times.to(device=rot_ref.device, dtype=rot_ref.dtype)

    if T != t.shape[0]:
        raise ValueError(f"times length {t.shape[0]} does not match number of frames {T}")

    # Relative orientation per frame and sensor: R_rel = R_ref^T * R_est
    R_rel = torch.matmul(rot_ref.transpose(-1, -2), rot_est)  # [T, S, 3, 3]

    # Convert all to yaw/pitch/roll, shape [T, S, 3]
    ypr = rotation_to_ypr(R_rel)  # [T, S, 3]

    # Prepare output drift tensor [S, 3]
    drift = torch.zeros((S, 3), dtype=ypr.dtype, device=ypr.device)

    # Linear regression slope per sensor and per YPR channel
    t_mean = t.mean()
    var_t = torch.mean((t - t_mean) ** 2)
    if var_t <= 0:
        # No temporal spread, drift undefined -> stay zero
        return drift

    for s in range(S):
        for axis in range(3):  # 0=yaw, 1=pitch, 2=roll
            y = ypr[:, s, axis]  # [T]
            cov_ty = torch.mean((t - t_mean) * (y - y.mean()))
            slope_deg_per_sec = cov_ty / var_t  # deg/s
            drift[s, axis] = slope_deg_per_sec * 60.0  # deg/min

    return drift

def get_yaw_pitch_roll_drift(est, ref, path):
    # Compute yaw/pitch/roll drift per minute
    fps = 60.0
    T = est.shape[0]
    times = torch.arange(T, dtype=torch.float32) / fps   # seconds

    # Convert to tensors [T, S, 3, 3]
    rot_ref_t = torch.tensor(ref, dtype=torch.float32)  # reference (OptiTrack)
    rot_est_t = torch.tensor(est, dtype=torch.float32)      # estimate  (sensor / SMPL)

    ypr_drift = drift_ypr_per_min_per_sensor(
        rot_ref=rot_ref_t,
        rot_est=rot_est_t,
        times=times,
    )  # [S, 3] = yaw, pitch, roll drift in deg/min

    print("\n=== Drift: YAW / PITCH / ROLL (deg/min) ===")
    for i in range(settings.S):
        yaw_d, pitch_d, roll_d = ypr_drift[i].tolist()
        print(
            f"Sensor {new_order[i]}: "
            f"yaw={yaw_d:.3f} deg/min, "
            f"pitch={pitch_d:.3f} deg/min, "
            f"roll={roll_d:.3f} deg/min"
        )
    print("==========================================\n")

    # append to file
    drift_file = os.path.join(path, "yaw_pitch_roll_drift.csv")
    rows = [{
        "device": new_order[i],
        "yaw_deg_per_min": ypr_drift[i,0].item(),
        "pitch_deg_per_min": ypr_drift[i,1].item(),
        "roll_deg_per_min": ypr_drift[i,2].item()
    } for i in range(settings.S)]

    df_out = pd.DataFrame(rows)

    if os.path.exists(drift_file):
        df_out.to_csv(drift_file, mode='a', header=False, index=False)
    else:
        df_out.to_csv(drift_file, mode='w', header=True, index=False)

    print(f"Yaw/Pitch/Roll drift appended to {drift_file}")


def get_orientation_error(est, ref, nameEst, nameRef, new_order, path, fps: float = 60.0):
    """Compute per-second orientation error (in deg) between two rotation sequences.

    The inputs can be either rotation matrices of shape [T, S, 3, 3] or quaternions
    of shape [T, S, 4]. The error is computed as the geodesic angle between
    rotations (uses rotation_error_deg()).

    Results are averaged per second and saved to a CSV file named `ori_error_<nameEst>_<nameRef>.csv` in `path` with columns:
        time, sensor, error_deg
    where time is in seconds (0, 1, 2, ...), sensor uses the IDs from `new_order`.
    The file is overwritten on each call.
    """
    if est is None or ref is None:
        print("Orientation error: est or ref is None, skipping.")
        return

    # Convert inputs to tensors and rotation matrices 
    if not isinstance(est, torch.Tensor):
        est_t = torch.tensor(est, dtype=torch.float32)
    else:
        est_t = est
    if not isinstance(ref, torch.Tensor):
        ref_t = torch.tensor(ref, dtype=torch.float32)
    else:
        ref_t = ref

    est_t = est_t.clone()
    ref_t = ref_t.clone()

    # Convert quaternions to rotation matrices if needed
    if est_t.ndim == 3 and est_t.shape[-1] == 4:
        est_t = art.math.quaternion_to_rotation_matrix(
            est_t.reshape(-1, 4)
        ).view(est_t.shape[0], est_t.shape[1], 3, 3)
    if ref_t.ndim == 3 and ref_t.shape[-1] == 4:
        ref_t = art.math.quaternion_to_rotation_matrix(
            ref_t.reshape(-1, 4)
        ).view(ref_t.shape[0], ref_t.shape[1], 3, 3)

    if est_t.shape != ref_t.shape:
        raise ValueError(f"est and ref must have same shape, got {est_t.shape} vs {ref_t.shape}")

    # Compute per-frame, per-sensor orientation error in degrees
    err_deg_frame = rotation_error_deg(ref_t, est_t)

    T = err_deg_frame.shape[0]
    S = err_deg_frame.shape[1]
    frames_per_sec = int(round(fps))
    if frames_per_sec <= 0:
        raise ValueError("fps must be positive")

    num_seconds = math.ceil(T / frames_per_sec)

    rows = []
    for sec in range(num_seconds):
        start = sec * frames_per_sec
        end = min((sec + 1) * frames_per_sec, T)
        if start >= end:
            continue

        # Average error over frames within this second, per sensor
        err_sec = err_deg_frame[start:end]  # [K, S]
        err_sec_mean = err_sec.mean(dim=0)  # [S]

        t_sec = float(sec)
        for s in range(S):
            sensor_id = new_order[s] if new_order is not None else s
            rows.append({
                "time": t_sec,
                "sensor": int(sensor_id),
                "error_deg": float(err_sec_mean[s].item()),
            })

    out_file = os.path.join(path, f"ori_error_{nameEst}_{nameRef}.csv")
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_file, index=False)

    print(f"Orientation error saved to {out_file}")


def get_position_error_optitrack(
    pose,
    tran,
    betas,
    opt_pos,
    name: str,
    new_order,
    path,
    fps: float = 60.0,
    chunk_size: int = 2000,
):
    """
    Compute joint/vertex position error w.r.t. OptiTrack sensor positions.

    Uses batched + chunked SMPL forward kinematics (same strategy as other
    metrics) and compares the selected mesh vertices (new_vi_mask) against
    OptiTrack sensor positions.

    Args:
        pose:     (T,72) SMPL pose (axis-angle)
        tran:     (T,3)  SMPL translation
        betas:    (1,10) SMPL shape parameters
        opt_pos:  (T,S,3) OptiTrack sensor positions (already aligned)
        name:     string identifier for output (e.g. "pelvis_aligned", "post_opt")
        new_order:list of sensor IDs (length S)
        path:     output directory
        fps:      frames per second
        chunk_size: FK batch size to avoid OOM

    Saves:
        CSV file `pos_error_<name>.csv` with columns:
            sensor, mean_error_m, std_error_m
    """

    device = get_device()

    pose_t = to_tensor(pose, device=device)
    tran_t = to_tensor(tran, device=device)
    opt_pos_t = to_tensor(opt_pos, device=device)

    T = pose_t.shape[0]
    S = opt_pos_t.shape[1]

    # Accumulate per-sensor errors over all frames
    err_accum = [[] for _ in range(S)]

    with torch.no_grad():
        start = 0
        while start < T:
            end = min(start + chunk_size, T)

            pose_chunk = pose_t[start:end]
            tran_chunk = tran_t[start:end]

            # FK (identical to visualization / optimization)
            verts, _ = smpl_layer.fk(
                poses_body=pose_chunk[:, 3:],
                betas=betas,
                poses_root=pose_chunk[:, :3],
                trans=tran_chunk,
            )  # (B, V, 3)

            # Select sensor-corresponding vertices
            verts_sel = verts[:, new_vi_mask]          # (B, S, 3)
            opt_sel   = opt_pos_t[start:end]           # (B, S, 3)

            # Per-frame Euclidean error
            diff = verts_sel - opt_sel
            err = torch.linalg.norm(diff, dim=-1)      # (B, S)

            # Accumulate
            for s in range(S):
                err_accum[s].append(err[:, s].detach().cpu())

            del pose_chunk, tran_chunk, verts, verts_sel, opt_sel, diff, err
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            start = end

    # Reduce statistics
    rows = []
    print(f"\n=== POSITION ERROR (OptiTrack) | {name} ===")
    for s in range(S):
        err_s = torch.cat(err_accum[s], dim=0)
        mean_err = err_s.mean().item()
        std_err  = err_s.std().item()

        sensor_id = new_order[s] if new_order is not None else s
        print(
            f"Sensor {sensor_id}: mean={mean_err:.4f} m, std={std_err:.4f} m"
        )

        rows.append({
            "sensor": int(sensor_id),
            "mean_error_m": mean_err,
            "std_error_m": std_err,
        })

    print("============================================\n")

    os.makedirs(path, exist_ok=True)
    out_file = os.path.join(path, f"pos_error_{name}.csv")
    pd.DataFrame(rows).to_csv(out_file, index=False)

    print(f"Position error saved to {out_file}")


def get_acceleration_error(
    acc_est,
    acc_ref,
    nameEst: str,
    nameRef: str,
    new_order,
    path,
    eps: float = 1e-6,
):
    """
    Compute acceleration error metrics between estimated and reference accelerations.

    Args:
        acc_est: [T,S,3] estimated accelerations (world frame)
        acc_ref: [T,S,3] reference accelerations (world frame)
        nameEst: name of estimated signal (e.g. "imu", "smpl")
        nameRef: name of reference signal (e.g. "optitrack")
        new_order: list of sensor IDs
        path: output directory
        eps: threshold for magnitude to consider angle meaningful

    Metrics computed (per sensor, then averaged over sensors):
        - RMSE of acceleration magnitude
        - Mean acceleration vector angle (deg), only where |a| > eps for both signals
        - Directional similarity:
            * RMSE of normalized acceleration vectors
            * Mean cosine similarity

    Saves:
        CSV file `acc_<nameEst>_<nameRef>.csv`
        with one row per sensor.
    """

    # Convert to tensors
    acc_est_t = torch.tensor(acc_est, dtype=torch.float32) if not isinstance(acc_est, torch.Tensor) else acc_est.clone()
    acc_ref_t = torch.tensor(acc_ref, dtype=torch.float32) if not isinstance(acc_ref, torch.Tensor) else acc_ref.clone()

    acc_est_t = acc_est_t.to(device=get_device())
    acc_ref_t = acc_ref_t.to(device=get_device())

    if acc_est_t.shape != acc_ref_t.shape:
        raise ValueError(f"acc_est and acc_ref must have same shape, got {acc_est_t.shape} vs {acc_ref_t.shape}")

    if acc_est_t.ndim != 3 or acc_est_t.shape[-1] != 3:
        raise ValueError("Accelerations must have shape [T,S,3]")

    T, S, _ = acc_est_t.shape

    rows = []

    for s in range(S):
        sensor_id = new_order[s] if new_order is not None else s

        a_est = acc_est_t[:, s, :]  # (T,3)
        a_ref = acc_ref_t[:, s, :]  # (T,3)

        # --- Magnitude RMSE ---
        mag_est = torch.linalg.norm(a_est, dim=1)
        mag_ref = torch.linalg.norm(a_ref, dim=1)
        rmse_mag = torch.sqrt(torch.mean((mag_est - mag_ref) ** 2)).item()

        # --- Vector angle (only meaningful if magnitudes are large enough) ---
        valid = (mag_est > eps) & (mag_ref > eps)
        if valid.any():
            a_est_n = a_est[valid] / mag_est[valid].unsqueeze(1)
            a_ref_n = a_ref[valid] / mag_ref[valid].unsqueeze(1)

            # Cosine similarity and angle
            cos_sim = torch.sum(a_est_n * a_ref_n, dim=1).clamp(-1.0, 1.0)
            angle_deg = torch.acos(cos_sim) * 180.0 / torch.pi
            mean_angle_deg = angle_deg.mean().item()

            # Directional RMSE on normalized vectors
            dir_rmse = torch.sqrt(torch.mean((a_est_n - a_ref_n) ** 2)).item()
            mean_cos_sim = cos_sim.mean().item()
        else:
            mean_angle_deg = float("nan")
            dir_rmse = float("nan")
            mean_cos_sim = float("nan")

        rows.append({
            "sensor": int(sensor_id),
            "rmse_acc_magnitude": rmse_mag,
            "mean_acc_angle_deg": mean_angle_deg,
            "dir_rmse": dir_rmse,
            "mean_cosine_similarity": mean_cos_sim,
        })

        print(
            f"[ACC | Sensor {sensor_id}] "
            f"RMSE|a|={rmse_mag:.4f}, "
            f"angle={mean_angle_deg:.3f} deg, "
            f"dir_RMSE={dir_rmse:.4f}, "
            f"cos={mean_cos_sim:.4f}"
        )

    # Save CSV
    os.makedirs(path, exist_ok=True)
    out_file = os.path.join(path, f"acc_{nameEst}_{nameRef}.csv")
    pd.DataFrame(rows).to_csv(out_file, index=False)

    print(f"Acceleration error metrics saved to {out_file}")

def lowpass_root(tran, pose, cutoff=6.0, fs=60.0):
    """
    Low-pass filter the root translation and root orientation.
    - Translation: Butterworth LPF applied per axis.
    - Orientation: Convert root axis-angle -> quaternion, smooth with smooth_quaternions(),
                   convert back to axis-angle.

    Args:
        tran: (N,3) translation array
        pose: (N,72) SMPL pose array (axis-angle)
        cutoff: LPF cutoff frequency in Hz
        fs: sampling rate in Hz

    Returns:
        tran_filt: (N,3) filtered translations
        pose_filt: (N,72) pose with filtered root orientations
    """

    import numpy as np
    from scipy.signal import butter, filtfilt
    from scipy.spatial.transform import Rotation as R
    import torch

    # ---------- FILTER TRANSLATION ----------
    tran_np = np.asarray(tran, dtype=np.float64)
    b, a = butter(2, cutoff / (0.5 * fs), btype="low")

    tran_filt = np.zeros_like(tran_np)
    for d in range(3):
        tran_filt[:, d] = filtfilt(b, a, tran_np[:, d])

    # ---------- FILTER ROOT ORIENTATION ----------
    pose_np = np.asarray(pose, dtype=np.float64)

    # extract root axis-angle
    root_aa = pose_np[:, :3]   # (N,3)

    # convert AA - RotMat - Quaternion
    R_root = M.axis_angle_to_rotation_matrix(
        torch.tensor(root_aa, dtype=torch.float32)
    )  # (N,3,3)
    q_root = R.from_matrix(R_root.numpy()).as_quat()    # (N,4) in x,y,z,w
    q_root = torch.tensor(q_root, dtype=torch.float32)

    # apply
    q_smooth = smooth_quaternions_slerp(q_root)
    
    # convert back 
    R_s = R.from_quat(q_smooth.numpy()).as_matrix()  # (N,3,3)
    aa_s = art.math.rotation_matrix_to_axis_angle(
        torch.tensor(R_s, dtype=torch.float32)
    ).numpy()  # (N,3)

    # update
    pose_filt = pose_np.copy()
    pose_filt[:, :3] = aa_s

    return tran_filt, pose_filt

def get_expected_world_rotation_per_subject(take):
    _r_swap = torch.tensor([[0, 1, 0],
                        [0, 0, 1],
                        [1, 0, 0]], dtype=torch.float32)

    _r_90 = torch.tensor([[0, 0, 1],
                        [0, 1, 0],
                        [-1, 0, 0]], dtype=torch.float32)
    # base = _r_wo_wx = _r_90 @ _r_swap
    base = _r_90 @ _r_swap

    if take in ["HB03"]:
        res = _r_90 @ _r_90 @ _r_90 @ base
    elif take in ["HE02", "HE03"]:
        res = _r_90 @ _r_90 @ base
    elif take in ["HC01", "HC02", "HC03", "HE01"]:
        res = _r_90 @ base
    else:
        print("Using default world orientation")
        res = base
    
    return res.T

def get_bad_vertices(subject):
    """
    Map bad OptiTrack sensor IDs to vertex-mask indices.

    Args:
        bad_sensor_ids: list[int]
            Sensor IDs in the ORIGINAL sensor convention (e.g. pelvis=0, left hand=1, ...)

    Returns:
        bad_vertex_slots: list[int]
            Indices into new_vi_mask / verts_sel that should be masked out.
    """
    take = subject

    if take in ["HA03"]:
        bad_sensor_ids = [5] # 0 = root, 1 = left hand etc; not in new_order yet
    elif take in ["HC02"]:
        bad_sensor_ids = [2, 5]
    elif take in ["HF01", "HF02"]:
        bad_sensor_ids = [2]
    elif take in ["HJ01"]:
        bad_sensor_ids = [1]
    else:
        return []

    if isinstance(bad_sensor_ids, int):
        bad_sensor_ids = [bad_sensor_ids]

    bad_vertex_slots = []

    for sensor_id in bad_sensor_ids:
        if sensor_id not in new_order:
            print(f"[WARN] sensor id {sensor_id} not in new_order, skipping")
            continue

        # slot in new_order == slot in new_vi_mask == slot in verts_sel
        slot = new_order.index(sensor_id)
        bad_vertex_slots.append(slot)

        v = new_vi_mask[slot].item()
        print(
            f"[Mask] sensor {sensor_id} "
            f"-> new_order slot {slot} "
            f"-> SMPL vertex {v}"
        )

    return bad_vertex_slots

def to_identity(rot, calib_front):
    """
    Left-multiply the inverse rotation at calib_front so that
    rot[calib_front] becomes identity for all sensors.

    Args:
        rot: np.ndarray or torch.Tensor of shape (T, S, 3, 3)
        calib_front: int, calibration frame index

    Returns:
        rot_id: same type as input, shape (T, S, 3, 3)
                with rot_id[calib_front] == Identity
    """

    is_torch = isinstance(rot, torch.Tensor)

    if not is_torch:
        rot_t = torch.tensor(rot, dtype=torch.float32)
    else:
        rot_t = rot.clone()

    # rot_t: (T, S, 3, 3)
    T, S = rot_t.shape[:2]

    # Reference rotation at calibration frame
    R0 = rot_t[calib_front]              # (S, 3, 3)
    R0_inv = R0.transpose(-1, -2)        # (S, 3, 3)

    # Apply correction to all frames
    rot_id = torch.matmul(rot_t, R0_inv.unsqueeze(0))  # (T, S, 3, 3)

    return rot_id if is_torch else rot_id.cpu().numpy()

############
# 
#
#
#
#
#
#
############

def save(smpl_file1, imu_file, raw_imu_file, imu_2_uwb, uwb_file, save_file, processed_uwb_file, beta, sequence,
         flush_root=False, flush_limbs=False, be_fast=False, full_opt=False, synthesize_data=False, metrics=False, video=0):
    """
    Do everything.
    Loads and transforms data, runs optimizations, saves results, saves metrics.
    """
    print("Loading data ...")
    assert not (be_fast and full_opt), "Cannot be fast and do full optimization together."
    if be_fast: print("Skipping optimizations (fast=True)")

    if full_opt:
        metrics=True

    info_csv = pd.read_csv(os.path.join(paths.exec_dir, 'info.csv'), header=0)
    take_info = info_csv[info_csv['take']==sequence].iloc[0]
    back_cut = take_info['back_manual_cutoff']
    if back_cut is None:
        back_cut = 0
    if back_cut is not None and back_cut > 0:
        print(f"Manual Cut: Cutting last {back_cut} frames from sequence '{sequence}'")
    elif back_cut < 0:
        back_cut = 0
    data1 = np.load(smpl_file1) #!list(data1.keys())

    imu_df = pd.read_csv(imu_file)
    map_df = pd.read_csv(imu_2_uwb)
    uwb_df = pd.read_csv(uwb_file)

    assert len(data1['poses'])==len(imu_df)/settings.S
    
    #################### distance matrix ####################
    # find the 1-1 imu-uwb mapping
    imu_seqs = imu_df[imu_df['device']==0]['sequence'].to_numpy()
    uwb_seqs = map_df[map_df['imu_sequence'].isin(imu_seqs)]['uwb_sequence'].to_numpy()
    assert len(imu_seqs) == len(uwb_seqs)

    # Make and load a compact UWB representation dictionary
    if not os.path.exists(processed_uwb_file): process_uwb_matrix(uwb_file, processed_uwb_file, uwb_seqs)
    uwb_dict = np.load(processed_uwb_file, allow_pickle=True)

    uwb_real = np.array([uwb_dict[str(uwb_seqs[i])].item()['dis_fil'] for i in range(uwb_seqs.shape[0])]) # sensor reading
    uwb_optitrack = np.array([uwb_dict[str(uwb_seqs[i])].item()['dis_gt'] for i in range(uwb_seqs.shape[0])]) # GT uwb from optitrack
    ############################################################
    # the mapping from sequence IDs to index:
    sequence_series = imu_df[imu_df['device']==0]['sequence']
    mapping = {original: idx for idx, original in enumerate(sequence_series)} # from sequence to index

    fname = smpl_name_1
    print("Processing file: ", fname)
    par_df = imu_df.copy()

    # Keep only sequences that exist in the imu data, sorted by sensor device ID
    filtered_df = par_df[par_df['sequence'].isin(sequence_series)]
    filtered_df = filtered_df.sort_values(by=['sequence', 'device'])
    
    # derive which indices in the original data this segment corresponds to
    idx_list = filtered_df[filtered_df['device']==0]['sequence'].map(mapping).tolist()
    assert len(idx_list) == len(filtered_df)/settings.S
    begin_idx, end_idx = idx_list[0], idx_list[-1]
    assert end_idx - begin_idx + 1 == len(idx_list) 

    ######################
    pose_wx = data1['poses'][begin_idx:end_idx+1]

    uwb = uwb_real[begin_idx:end_idx+1]
    if not be_fast:
        print("UWB pairwise distances:")
        for i in range(settings.S):
            for j in range(i):
                vals = uwb[:, i, j]
                print(f"Pair ({j},{i}) min={np.nanmin(vals):.4f} max={np.nanmax(vals):.4f} "
                    f"nan={np.isnan(vals).sum()}")
            
    uwb_opt = uwb_optitrack[begin_idx:end_idx+1]

    if back_cut > 0:
        pose_wx = pose_wx[:-back_cut]
        uwb_real = uwb_real[:-back_cut]
        uwb_optitrack = uwb_optitrack[:-back_cut]

    # global rotation, acceleration
    _rot     =  filtered_df[['qw', 'qx', 'qy', 'qz']] # sensor rotation
    _vacc    =  filtered_df[['ax_world_no_gravity', 'ay_world_no_gravity', 'az_world_no_gravity']] # global acc, no gravity
    _sensor_acc = filtered_df[['ax', 'ay', 'az']]
    _vacc_opt =  filtered_df[['opt_ax_world_no_gravity', 'opt_ay_world_no_gravity', 'opt_az_world_no_gravity']] # global acc, no g, rotated with optitrack and not sensor data
    _opt_rot =  filtered_df[['qw_gt', 'qx_gt', 'qy_gt', 'qz_gt']] # optitrack GT rotation reading
    _opt_pos =  filtered_df[['x_gt', 'y_gt', 'z_gt']] # optitrack GT position reading

    _rot = _rot.to_numpy().reshape(-1, settings.S, 4)
    _vacc = _vacc.to_numpy().reshape(-1, settings.S, 3)
    _sensor_acc = _sensor_acc.to_numpy().reshape(-1, settings.S, 3)
    _vacc_opt = _vacc_opt.to_numpy().reshape(-1, settings.S, 3)
    _opt_rot = _opt_rot.to_numpy().reshape(-1, settings.S, 4)
    _opt_pos = _opt_pos.to_numpy().reshape(-1, settings.S, 3)

    if back_cut > 0:
        _rot = _rot[:-back_cut]
        _vacc = _vacc[:-back_cut]
        _vacc_opt = _vacc_opt[:-back_cut]
        _sensor_acc = _sensor_acc[:-back_cut]
        _opt_rot = _opt_rot[:-back_cut]
        _opt_pos = _opt_pos[:-back_cut]
        

    '''
    Re-order:
    current order: pelvis, lr wrists, head, lr knee --- 0,1,2,3,4,5  -- 6,7,8,9,10,11
    expect order : lr wrist, lr knee, head, root    --- 1,2,4,5,3,0  -- 7,8,10,11,9,6

    # Coordinate transformation
    # xsens: x, y ,z
    # opt: y, z, x
    '''
    #################################### re-ordering ####################################
    print("Starting reordering ...")
    rot_wo = _rot[:, new_order, :]
    acc_wo = _vacc[:, new_order, :] * 1.0 # in ms^2
    acc_sensor = _sensor_acc[:, new_order, :] * 9.81 # in m/s^2
    acc_wo_opt = _vacc_opt[:, new_order, :] * 1.0 # in ms^2
    opt_rot_wo = _opt_rot[:, new_order, :]
    opt_pos_wo = _opt_pos[:, new_order, :]

    opt_pos_wo = opt_pos_wo[begin_idx:end_idx+1]
    opt_rot_wo = opt_rot_wo[begin_idx:end_idx+1]

    archive_opt_pos_wo = opt_pos_wo.copy()
    archive_opt_rot_wo = opt_rot_wo.copy()
    archive_rot_wo = rot_wo.copy()

    #################################### filter Optitrack pos+rot ##################################
    print("Processing OptiTrack ...")
    new_opt_pos_wo, new_opt_rot_wo = raw_process_optitrack(opt_pos_wo, opt_rot_wo, 
        new_order=new_order,
        visualize_angles=False,
        visualize_velocity=False
        )

    if False: # Visualize before/after filtering
        opt_acc = _syn_acc(opt_pos_wo)
        opt_dist = _syn_uwb(opt_pos_wo)

        new_opt_acc = _syn_acc(new_opt_pos_wo)
        new_opt_dist = _syn_uwb(new_opt_pos_wo)

        vl.vis_acc2(new_order, opt_acc, new_opt_acc, "before", "after")
        vl.vis_uwb(opt_dist, new_opt_dist, "before", "after")
    
    # update opti pos/rot
    opt_pos_wo = new_opt_pos_wo
    opt_rot_wo = new_opt_rot_wo

    # convert quaternion to rotmat 
    opt_rot_wo = art.math.quaternion_to_rotation_matrix(
        torch.tensor(opt_rot_wo.reshape(-1,4), dtype=torch.float32)
    ).view(opt_rot_wo.shape[0], opt_rot_wo.shape[1], 3, 3).numpy()

    rot_wo = art.math.quaternion_to_rotation_matrix(
        torch.tensor(rot_wo.reshape(-1,4), dtype=torch.float32)
    ).view(rot_wo.shape[0], rot_wo.shape[1], 3, 3).numpy()
    

    #################################### World Transformations ####################################
    print("Transforming coordinate systems ...")
    calib_front = take_info['calib_front']
    calib_back = take_info['calib_back']

    R_wx_wo = None
    R_wo_wx = None

    # Use expected world rotation
    R_wx_wo = get_expected_world_rotation_per_subject(sequence)


    ####### TRANSLATION ########
    if True:
        # Use OptiTrack root rigid-body (pelvis) position as translation in Opti world
        root_idx = new_order.index(0)
        tran_wo = opt_pos_wo[:, root_idx, :]  # (N,3) translation sequence in Opti world
        tran_wo = tran_wo[begin_idx:end_idx+1]
        tran_wo[:, 0] -= tran_wo[0, 0]  # reset x
        tran_wo[:, 1] -= tran_wo[0, 1]  # reset y
        # z-axis intentionally not reset (up-axis)

    ###### BETAS ########
    # Normalize betas globally: ensure torch.Tensor of shape (1,10)
    if not isinstance(beta, torch.Tensor):
        beta = torch.tensor(beta, dtype=torch.float32, device=get_device())
    else:
        beta = beta.to(device=get_device(), dtype=torch.float32)
    if beta.ndim == 1:
        beta = beta.view(1, -1)
    beta = beta[:, :10]
    
    ################## CONVERT WORLDS ##################

    ### World OptiTrack
    pose_wo, _, _, _, _, _, _ = convert_all(R_wx_wo, pose_wx)
            
    ### convert to something aitviewer can display, as Wo is Z-up; rotate 90 deg to get y-up
    convert_opti_vis = R_x_90cw
    pose_vis, tran_vis, opt_pos_vis, opt_rot_vis, rot_vis, acc_vis, _ = convert_all(convert_opti_vis, pose_wo, tran_wo, opt_pos_wo, opt_rot_wo, rot_wo, acc_wa=acc_wo)
    _, _, _, _, _, acc_vis_opt, _ = convert_all(convert_opti_vis, acc_wa=acc_wo_opt) # just to visualize later

    archive_pose_vis = pose_vis.copy()
    archive_tran_vis = tran_vis.copy()

    if metrics:
        print("Computing pre-optimization jitter ")
        compute_and_save_jitter(
            pose=pose_vis[:2000] if not full_opt else pose_vis,
            tran=tran_vis[:2000] if not full_opt else tran_vis,
            betas=beta,
            save_dir=save_file,
            name="raw",
            fps=60.0,
        )

    tran_vis, pose_vis = lowpass_root(tran_vis, pose_vis, fs=60.0)

    # Set bad vertices to ignore during optimization
    bad_vertices = get_bad_vertices(sequence)
    vertex_mask = torch.ones(len(new_vi_mask), dtype=torch.bool)
    vertex_mask[bad_vertices] = False

    # optimize root orientation + translation with inverse kinematics
    if not be_fast and True:
        pose_vis, tran_vis = root_optimization_ik(
            pose_vis,
            tran_vis,
            opt_pos_vis,
            beta,
            save_file,
            frames=2000 if not full_opt else None,
            flush_root=flush_root,
            verbose=False,
            vertex_mask=vertex_mask,
        )
    
    if metrics:
        get_position_error_optitrack(
            pose_vis[:2000] if not full_opt else pose_vis, 
            tran_vis[:2000] if not full_opt else tran_vis, 
            beta, 
            opt_pos_vis[:2000] if not full_opt else opt_pos_vis, 
            "afterpelvis", new_order, save_file)

    # Optimize limb poses (lower arms + lower legs)
    if not be_fast and True:
        pose_vis = optimize_limb_pose_sequence(
            pose=pose_vis,
            tran=tran_vis,
            opt_pos=opt_pos_vis,
            betas=beta,
            save_file=save_file,
            joint_ids=(1,2, 16,17, 18,19), # (1,2=lr leg (hips), 4,5=lr knee, 16,17=lr shoulder, 18,19=lr elbow) 
            frame_indices=range(2000) if not full_opt else None,
            num_iters=30,
            lr=1e-2,
            flush_limb=flush_limbs,
            verbose=False,
            vertex_mask=vertex_mask,
        )

    # Not recommended to do after optimization. Gives subjectively qualtiative worse results.
    # tran_vis, pose_vis = lowpass_root(tran_vis, pose_vis, fs=60.0)

    #################################### correct orientations ####################################
    opt_rot_vis_static = None
    rot_vis_static = None
    if True: # Correct orientations with static rotations
        print("Correcting orientations (with static rotations)")
        opt_rot_vis_static = correct_rot_static(opt_rot_vis)
        rot_vis_static = correct_rot_static(rot_vis)
        
    opt_rot_vis_vertex = None
    rot_vis_vertex = None
    if True: # Correct orientations with vertex orientations
        R_v_w_tpose_vis= get_vertex_ori(pose_vis, tran_vis, beta, tpose=calib_front, vertices=new_vi_mask)
        print("Correcting orientations using vertex orientations...")
        opt_rot_vis_vertex  = correct_rot_with_vertex(
            opt_rot_vis, 
            R_v_w_tpose_vis, 
            calib_front
        )
        rot_vis_vertex  = correct_rot_with_vertex(
            rot_vis, 
            R_v_w_tpose_vis, 
            calib_front
        )
    
    opt_rot_vis = opt_rot_vis_static if opt_rot_vis_static is not None else opt_rot_vis_vertex
    rot_vis = rot_vis_static if rot_vis_static is not None else rot_vis_vertex

    # Estimate ground height from given interval
    if not be_fast and True: 
        print("Estimating ground height")
        axis = 1 # x y z = 0 1 2
        ground_height = estimate_ground_height(tran_vis, pose_vis, beta, 0, 10000, axis=axis)
        tran_vis[:, axis] -= ground_height
    
    print("Computing vertex orientations for longer sequence ...")
    R_v_w_seq = None
    R_v_w_seq = get_vertex_ori_sequence(
        pose_vis,
        tran_vis,
        beta,
        start_idx=0,
        end_idx=len(pose_vis) if full_opt else 2000,
        vertices=new_vi_mask,
        device=C.device,
    )

    limit = len(pose_vis) if full_opt else 2000
    if metrics: # Metrics
        print("Calculating metrics ...")


        rot_vis_limited = rot_vis[:limit]
        opt_rot_vis_limited = opt_rot_vis[:limit]
        R_v_w_seq_limited = R_v_w_seq[:limit] if R_v_w_seq is not None else None

        rot_vis_vertex_limited = rot_vis_vertex[:limit] if rot_vis_vertex is not None else None
        opt_rot_vis_vertex_limited = opt_rot_vis_vertex[:limit] if opt_rot_vis_vertex is not None else None


        # Jitter post-optimization
        compute_and_save_jitter(
            pose=pose_vis[:limit],
            tran=tran_vis[:limit],
            betas=beta,
            save_dir=save_file,
            name="optimized",
            fps=60.0,
        )

        # Compute yaw/pitch/roll drift per minute
        get_yaw_pitch_roll_drift(est=rot_vis, ref=opt_rot_vis, path=save_file)

        # Compute Drift (deg/min)
        get_drift(est=rot_vis, ref=opt_rot_vis, new_order=new_order, name="sensor-optitrack", path=save_file, offset_frames=60)
        get_drift(est=rot_vis_vertex, ref=opt_rot_vis_vertex, new_order=new_order, name="sensorvertex-optitrackvertex", path=save_file, offset_frames=60)
        get_drift(est=R_v_w_seq, ref=opt_rot_vis_vertex, new_order=new_order, name="smpl-optitrackvertex", path=save_file, offset_frames=60)

        # Compute Orientation Error (deg)
        get_orientation_error(rot_vis_limited, opt_rot_vis_limited, "sensor", "optitrack", new_order, save_file)
        get_orientation_error(rot_vis_limited, R_v_w_seq_limited, "sensor", "smpl", new_order, save_file)
        get_orientation_error(R_v_w_seq_limited, opt_rot_vis_limited, "smpl", "optitrack", new_order, save_file)

        get_orientation_error(rot_vis_vertex_limited, opt_rot_vis_vertex_limited, "sensorvertex", "optitrackvertex", new_order, save_file)
        get_orientation_error(rot_vis_vertex_limited, R_v_w_seq_limited, "sensorvertex", "smpl", new_order, save_file)
        get_orientation_error(R_v_w_seq_limited, opt_rot_vis_vertex_limited, "smpl", "optitrackvertex", new_order, save_file)

        get_tpose_error(est=opt_rot_vis_limited, ref=R_v_w_seq_limited, new_order=new_order, path=save_file, tpose_frame=calib_front)

        get_position_error_optitrack(
            pose_vis[:limit], 
            tran_vis[:limit], 
            beta, 
            opt_pos_vis[:limit], 
            "afterlimbs", new_order, save_file)


    if not full_opt: # server side cannot visualize
        # vl.vis_smpl(pose_wo,tran_wo, opt_pos_wo, opt_rot_wo, rot_wo, beta1=beta, front=True)
        vl.vis_smpl(pose_vis,tran_vis, opt_pos_vis, opt_rot_vis, rot_vis, beta1=beta, video=video, vertex_ori=R_v_w_seq)
    

    #################################### synthetic ####################################
    # syn_rot = None
    syn_acc = None
    syn_vert_pos = None
    syn_dismat = None

    if synthesize_data:
        print("Calculating synthetic data ...")
        device = get_device()
        chunk_size = 2000

        T = pose_vis.shape[0]
        S = len(new_vi_mask)

        # Output buffers on CPU
        syn_vert_pos = np.zeros((T, S, 3), dtype=np.float32)

        with torch.no_grad():
            start = 0
            while start < T:
                end = min(start + chunk_size, T)
                B = end - start

                # Move chunk to device
                pose_chunk = to_tensor(pose_vis[start:end], device=device)
                tran_chunk = to_tensor(tran_vis[start:end], device=device)

                # FK on chunk only
                _, _, verts_chunk = FK(tran_chunk, pose_chunk, beta)
                # verts_chunk: (B, V, 3)

                # Select sensor-corresponding vertices
                verts_sel = verts_chunk[:, new_vi_mask]   # (B, S, 3)

                # Copy back to CPU buffer
                syn_vert_pos[start:end] = verts_sel.detach().cpu().numpy()

                # Free GPU memory aggressively
                del pose_chunk, tran_chunk, verts_chunk, verts_sel
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                start = end
            
        # syn_dismat = torch.cdist(syn_vert_pos,syn_vert_pos).numpy() # N, S, S
        syn_acc = _syn_acc(syn_vert_pos)
        syn_acc_cpu = syn_acc.detach().cpu().numpy()
        syn_acc = gaussian_filter1d(syn_acc_cpu, sigma=2, axis=0)

    #####################################################################################

    print("Calculating OptiTrack synthetic data ...")
    # calculate the optitrack acc/uwb
    opt_acc = _syn_acc(opt_pos_vis)
    opt_dist = _syn_uwb(opt_pos_vis)

    if metrics:
        # with synthetic data
        get_acceleration_error(acc_vis[:limit], acc_wo_opt[:limit], "sensor-rotated-raw", "gt-rotated-raw", new_order=new_order, path=save_file)
        get_acceleration_error(opt_acc[:limit], acc_wo_opt[:limit], "optitrack-synth", "gt-rotated-raw", new_order=new_order, path=save_file)
        if syn_acc is not None:
            get_acceleration_error(syn_acc[:limit], opt_acc[:limit], "smpl-synthetic", "optitrack-synth", new_order=new_order, path=save_file)

    if full_opt:
        print("Saving data to npz ...")
        pose_wo, tran_wo, opt_pos_wo, opt_rot_wo, rot_wo, acc_wo, rot_vertex_wo = convert_all(convert_opti_vis.T, pose_vis, tran_vis, opt_pos_vis, opt_rot_vis, rot_vis, acc_vis, R_v_w_seq)

        out_data = {"pose": to_numpy(pose_vis),  # (N, 72)
                    "pose_wo": to_numpy(pose_wo),  # (N, 72) in wo frame
                    "pose_unoptimized_vis": to_numpy(archive_pose_vis),  # (N, 72) in vis frame, but no optimization"
                    "pose_raw_xsensframe": to_numpy(data1["poses"][begin_idx:end_idx+1]),  # (N, 72) in Xsens frame

                    "tran": to_numpy(tran_vis),  # (N, 3), Optitrack Translation in vis frame
                    "tran_wo": to_numpy(tran_wo),  # (N, 3), Optitrack Translation in wo frame
                    "tran_unoptimized_vis": to_numpy(archive_tran_vis),  # (N, 3) OptiTrack translation in vis frame, but no optimization
                    "tran_raw_xsensframe": to_numpy(data1["trans"][begin_idx:end_idx+1]),  # (N, 3) in Xsens frame
                    
                    # sensor readings
                    "rot":  to_numpy(rot_vis),            # (N, S, 3, 3) rotmat
                    "rot_wo":  to_numpy(rot_wo),            # (N, S, 3, 3) rotmat in wo frame
                    "acc":  to_numpy(acc_vis),            # (N, S, 3)
                    "acc_wo":  to_numpy(acc_wo),            # (N, S, 3) in wo frame
                    "acc_sensor":  to_numpy(acc_sensor),            # (N, S, 3) sensor frame acc
                    "acc_gtrotated": to_numpy(acc_vis_opt),  # (N, S, 3) # acc rotated with optitrack rot to remove sensor drift
                    "uwb":  to_numpy(uwb),               # (N, S, S), sensor UWB, frame independant

                    # OptiTrack ground truth
                    'opt_rot': to_numpy(opt_rot_vis),     # (N, S, 3, 3) rotmat
                    'opt_rot_wo': to_numpy(opt_rot_wo),     # (N, S, 3, 3) rotmat in wo frame
                    'opt_rot_wo_raw': to_numpy(archive_opt_rot_wo),     # (N, S, 3, 3) rotmat in wo frame, but no filtering
                    'opt_acc': to_numpy(opt_acc),        # (N, S, 3)
                    'opt_uwb': to_numpy(opt_dist),        # (N, S, S)
                    'opt_pos': to_numpy(opt_pos_vis),     # (N, S, 3) 
                    'opt_pos_wo': to_numpy(opt_pos_wo),     # (N, S, 3) in wo frame
                    'opt_pos_wo_raw': to_numpy(archive_opt_pos_wo),     # (N, S, 3) in wo frame, but no filtering
                    "opt_uwb_reading": to_numpy(uwb_opt),     # (N, S, S) # optitract UWB, frame independant

                    # synthetic from smpl model; all in vis frame
                    'syn_acc': to_numpy(syn_acc),             # (N, S, 3)
                    'syn_uwb': to_numpy(syn_dismat),          # (N, S, S)
                    'syn_pos': to_numpy(syn_vert_pos),        # (N, S, 3) 

                    # vertex orientation
                    'syn_vertex_rot': to_numpy(R_v_w_seq),          # (N, S, 3, 3)
                    'syn_vertex_rot_wo': to_numpy(rot_vertex_wo),          # (N, S, 3, 3)

                    'beta': to_numpy(beta),
                    'order': np.array(new_order), # = [1,2,4,5,3,0]. sensor id to slot mapping; e.g. sensor 0 (pelvis) is at slot new_order.index(0) = 5
                    'ji_mask': to_numpy(ji_mask), # joint index mapping to SMPL; uses 'order' formatting
                    'vi_mask': to_numpy(new_vi_mask), # vertex index mapping to SMPL; uses 'order' formatting
                    'R_vis_to_opti': to_numpy(convert_opti_vis.T), # rotation matrix to convert from vis world to opti world
                    'R_xsens_to_opti': to_numpy(R_wx_wo), # rotation matrix to convert from xsens world to optitrack world
                    'R_rigibody_to_sensor': to_numpy(R_rb_sensor), # rotation matrix to convert from rigidbody to sensor
                }
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        np.savez(os.path.join(save_file, f"{fname}_{timestamp}.npz"), **out_data)



    if False:
        # visulize to check the rot, acc, uwb)
        print("Visualizing results ...")

        if syn_acc is not None:
            vl.vis_acc(syn_acc, acc_vis, opt_acc, new_order)
        # vl.vis_uwb(opt_dist, syn_dismat, "Optitrack", "Synthetic")
        vl.vis_acc2(new_order, acc_vis, acc_vis_opt, "Sensor-rotated", "GT-rotated raw")
        vl.vis_acc2(new_order, acc_vis_opt, opt_acc, "GT-rotated Sensor", "Optitrack")
        # vl.vis_acc2(new_order, opt_acc, syn_acc, "Optitrack", "Synthetic") 
        # vl.vis_angle(opt_rot_vis, rot_vis, "Optitrack", "Sensor")

        ### If given, syn_rot (needs other FK than vl.FK as it does not return global rot)
        # vl.vis_angle(opt_rot_vis, syn_rot, "Optitrack ori", "Synthetic ori")
        # vl.vis_angle(rot_vis, syn_rot)


        ### compare the sensor readings and synthetic
        # vl.vis_uwb(uwb, syn_dismat, "Sensor", "Synthetic")
        # vl.vis_acc2(acc_vis, syn_acc, "Sensor", "Synthetic")


    ##################


if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description="Process IMU and UWB data with SMPL model.")
    arg_parser.add_argument('--flush-root', action='store_true', help='Flush and recompute root transformations.')
    arg_parser.add_argument('--flush-limbs', action='store_true', help='Flush and recompute limb poses.')
    arg_parser.add_argument('--fast', action='store_true', help='Skip optimizations to get a first glimpse if everything is correct.')
    arg_parser.add_argument('--full', action='store_true', help='Run full optimization (longer).')
    arg_parser.add_argument('--synth', action='store_true', help='Synthesize data (acc, uwb, ...).')
    arg_parser.add_argument('--metrics', action='store_true', help='Compute and save 2000-frame metrics.')
    arg_parser.add_argument("--video", type=int,
                        help="Number of Segment to visualize, 0=0-10000, 1=10000-20000,... If video=-1, it takes the last 10k frames.", default=0)
    arg_parser.add_argument('--sequence', type=str, help='SequenceTake name to process (e.g. AA01). Use this careful, it takes the gender of the paths.current_subject_folder!')
    arg_parser.add_argument(
        '--dir-eval',
        type=str,
        default=None,
        help='Comma-separated list of sequence names to evaluate, e.g. CC01,CC02'
    )

    args = arg_parser.parse_args()
    uwb_imu_dir = paths.imu_uwb_opt_processed_data
    raw_uwb_dir = paths.imu_uwb_opt_raw_data
    xsens_gt_dir = paths.xsens_gt_dir

    # Determine which sequences to run
    if args.dir_eval is not None:
        sequences = [
            s.strip() for s in args.dir_eval.split(",")
            if len(s.strip()) > 0
        ]
        if len(sequences) == 0:
            raise ValueError(
                "--dir-eval was provided but no valid sequence names were parsed. Use it as AA01,AA02,..."
            )
        print("Evaluating sequences ", sequences)

    elif args.sequence:
        sequences = [args.sequence]

    else:
        sequences = [paths.current_subject_folder]

    for sequence in sequences:
        try:

            save_dir = paths.results_dir

            df = pd.read_csv(os.path.join(paths.exec_dir, 'info.csv'), header=0)

            name_to_beta = get_shape(os.path.join(paths.exec_dir, 'shape.csv'))

            take_name = sequence
            smpl_name_1 = sequence
            smpl_name_1 = "".join(smpl_name_1.split()) # clean spaces
            print("Current Sequence: ", smpl_name_1)
            beta1 = name_to_beta[smpl_name_1]['Beta']

            smpl_file1 =  os.path.join(xsens_gt_dir, smpl_name_1)+'.npz'

            imu_file = os.path.join(uwb_imu_dir, take_name, 'imu_gt.csv')
            raw_imu_file = os.path.join(raw_uwb_dir, take_name, 'processed_imu.csv')
            imu_2_uwb =os.path.join(uwb_imu_dir, take_name, 'map_imu_uwb.csv')
            uwb_file = os.path.join(raw_uwb_dir, take_name, 'processed_uwb.csv')
            processed_uwb_file = os.path.join(uwb_imu_dir, take_name, 'uwb_dict.npz')

            save_file = os.path.join(save_dir, take_name)
            os.makedirs(save_file, exist_ok=True)

            save(smpl_file1, imu_file, raw_imu_file, imu_2_uwb, uwb_file, save_file, processed_uwb_file, beta1, sequence,
                flush_root=args.flush_root, flush_limbs=args.flush_limbs,  be_fast=args.fast, full_opt=args.full, synthesize_data=args.synth,
                metrics=args.metrics, video=args.video)
            
        except KeyboardInterrupt:
            print("Interrupted.")
            sys.exit(0)
        except Exception as e:
            print(f">>> [ERROR] processing sequence {sequence} failed: {e}.")
            traceback.print_exc()
