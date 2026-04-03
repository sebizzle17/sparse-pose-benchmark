import numpy as np
import os
import pandas as pd


from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer
from aitviewer.renderables.spheres import Spheres
from config import paths
from config import settings
import torch
import argparse

def vis_pelvis(resampled_imu_path=None, joint=0, start=0, end=-1):
    ## read resampled imu
    df = pd.read_csv(resampled_imu_path)
    pelvis_df= df[df['device'] == joint]

    pelvis_df = pelvis_df[start:end]

    pelvis = pelvis_df[['y_gt', 'z_gt', 'x_gt']].to_numpy()
    spheres_all = Spheres(pelvis.reshape(-1, 1, 3), color=(1.0, 0.0, 0.0, 0.5), position=np.array([0, 0.0, 0.0]))
    v.scene.add(spheres_all)

def vis_pelvis_trans(trans, poses, color=(0.0, 0.0, 1.0, 0.5)):
    """
    Visualize pelvis joint (joint 0) trajectory based on poses + trans.
    Args:
        trans: (N, 3) array of global translations
        poses: (N, 72) SMPL pose parameters (axis-angle)
        color: RGBA tuple
    """
    N = poses.shape[0]
    if N > 10000:
        N = 10000
    betas = torch.zeros((N, 10), dtype=torch.float32, device=C.device)
    poses_torch = torch.tensor(poses, dtype=torch.float32, device=C.device)
    trans_torch = torch.tensor(trans, dtype=torch.float32, device=C.device)

    if True:
        poses_torch = poses_torch[:N]
        trans_torch = trans_torch[:N]
    else:
        poses_torch = poses_torch[N:]
        trans_torch = trans_torch[N:]


    smpl_output = smpl_layer(
        poses_body=poses_torch[:, 3:],
        poses_root=poses_torch[:, :3],
        trans=trans_torch,
        betas=betas
    )

    # Depending on aitviewer version, smpl_layer may return (vertices, joints) or an object with .joints
    if isinstance(smpl_output, tuple):
        vertices, joints = smpl_output
    else:
        joints = smpl_output.joints

    joints = joints.detach().cpu().numpy()
    pelvis_traj = joints[:, 0:1, :]  # joint 0 is pelvis
    spheres_all = Spheres(pelvis_traj, color=color, position=np.array([0, 0.0, 0.0]))
    v.scene.add(spheres_all)

def vis_smpl_front(smpl_path='', vis_opt=-1):
    data = np.load(smpl_path)
    poses = data['poses']
    trans = data['trans']
    if vis_opt==1: opt_trans = data["opt_trans"]

    if poses.shape[0] > 10000:
        # if sequence too long, aitviewer has trouble visualizing

        poses = poses[:10000]
        trans = trans[:10000]
        if vis_opt==1: opt_trans = opt_trans[:10000]
    
    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=poses[:, 3:], poses_root=poses[:, :3], trans=trans)
    v.scene.add(smpl_seq)

    if vis_opt==1:
        # # visualize smpl with optitrack trajectory
        smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=poses[:, 3:], poses_root=poses[:, :3], trans=opt_trans, color = (0.3, 0.3, 0.3, 0.8))
        v.scene.add(smpl_seq)

def vis_smpl_back(smpl_path='', vis_opt=-1):
    data = np.load(smpl_path)
    poses = data['poses']
    trans = data['trans']
    if vis_opt==1: opt_trans = data["opt_trans"]

    if poses.shape[0] > 10000:
        # if sequence too long, aitviewer has trouble visualizing
        poses = poses[-10000:]
        trans = trans[-10000:]
        if vis_opt==1: opt_trans = opt_trans[-10000:]
    
    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=poses[:, 3:], poses_root=poses[:, :3], trans=trans)
    v.scene.add(smpl_seq)

    if vis_opt==1:
        # # visualize smpl with optitrack trajectory
        smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=poses[:, 3:], poses_root=poses[:, :3], trans=opt_trans, color = (0.3, 0.3, 0.3, 0.8))
        v.scene.add(smpl_seq)

def sync_xsens_opt_df(
    smpl_path,
    resampled_imu_path,
    index,
    save_path,
    start,
    end,
    manual_offset_frames_smpl=0,
):
    SEARCH_JUMP_START = 500 # original 500 frames
    SEARCH_JUMP_END = 1200 # original 1200 frames
    EXTRA_FRAMES_OPTI = 0
    # Read XSens in SMPL format
    data = np.load(smpl_path)
    poses = data['poses']
    trans = data['trans']
    print('xsens     length: ', poses.shape[0])
   
    ## read imu
    df = pd.read_csv(resampled_imu_path)
    pelvis_df = df[df['device'] == index][start: end]

    # need to cut the front and back to get the highest point
    front_index = np.argmax(pelvis_df.iloc[:SEARCH_JUMP_START]['z_gt']) + EXTRA_FRAMES_OPTI
    pelvis_df = pelvis_df.iloc[front_index:]
    # # back !!! remove if there is no jump in the end
    back_index = np.argmax(pelvis_df.iloc[-SEARCH_JUMP_END:]['z_gt'])
    pelvis_df = pelvis_df.iloc[:-(SEARCH_JUMP_END - back_index)]
    print("found jump at ", front_index, " to ", pelvis_df.shape[0] + start - SEARCH_JUMP_END + back_index)

    pelvis = pelvis_df[['y_gt', 'z_gt', 'x_gt']].to_numpy()
    print("optitrack length: ", pelvis.shape[0])

    ################################
    # Synchronize the start jump
    print("min(opti", pelvis.shape[0], ", xsens", poses.shape[0], ")")
    motion_length = min(trans.shape[0], pelvis.shape[0])

    if abs(trans.shape[0]-pelvis.shape[0]) > 30:
        print("WARNING: Are you sure the sequences are aligned? The length difference is 0.5 sec.")
    
    print("Cutting opti from ", pelvis.shape[0], " to ", motion_length)
    pelvis = pelvis[:motion_length]

    print("Cutting xsens from ", trans.shape[0], " to ", motion_length)

    # # --- Manual SMPL time shift (does NOT affect OptiTrack) ---
    if manual_offset_frames_smpl > 0:
        poses = poses[manual_offset_frames_smpl:motion_length]
        trans = trans[manual_offset_frames_smpl:motion_length]
        pelvis = pelvis[:poses.shape[0]]
    elif manual_offset_frames_smpl < 0:
        offset = abs(manual_offset_frames_smpl)
        poses = poses[:motion_length - offset]
        trans = trans[:motion_length - offset]
        pelvis = pelvis[offset:offset + poses.shape[0]]
    else:
        poses = poses[:motion_length]
        trans = trans[:motion_length]

    trans[:, [0,2]] -= trans[0, [0,2]]-pelvis[0, [0,2]]
    
    out_data = {"poses": poses, 
                "trans": trans,
                "opt_trans":pelvis,
                "mocap_framerate": data["mocap_framerate"]}
    np.savez(save_path, **out_data)

    return pelvis_df['sequence'].min()
   

def sync_all(imu_path, smpl1, seq_min1, info_csv, smpl_name_1):

    df = pd.read_csv(imu_path)
    pelvis_df = df[df['device'] == 0]
    pelvis_df = pelvis_df.reset_index(drop=True)

    seq_min1_idx = pelvis_df[pelvis_df['sequence']==seq_min1].index.item()
    min_idx = seq_min1_idx

    data1 = np.load(smpl1)
    poses1 = data1['poses']
    trans1 = data1['trans']
    opt_trans1 = data1['opt_trans']
    cut_len = poses1.shape[0]

    out_data = {"poses": poses1, 
                "trans": trans1,
                "opt_trans": opt_trans1,
                "mocap_framerate": data1["mocap_framerate"]}
    np.savez(smpl1.replace('/smpl_opt/', '/smpl_gt/'), **out_data)

    seq_min = pelvis_df.iloc[min_idx]['sequence']
    seq_max = pelvis_df.iloc[min_idx+cut_len-1]['sequence']

    filtered_df = df[(df['sequence'] >= seq_min) & (df['sequence'] <= seq_max)]

    assert len(filtered_df)==settings.S*trans1.shape[0], f"length mismatch between imu and smpl after sync: imu {len(filtered_df)} vs smpl {trans1.shape[0]}."
    filtered_df.to_csv(imu_path.replace('imu_60hz.csv', 'imu_gt.csv'), index=False)

    # --- Write final_length into info.csv ---
    if os.path.exists(info_csv):
        info_df = pd.read_csv(info_csv)
        if 'final_length' not in info_df.columns:
            raise KeyError("final_length column missing in info.csv")

        row_mask = info_df['take'] == smpl_name_1
        if row_mask.any():
            info_df.loc[row_mask, 'final_length'] = int(cut_len)
            info_df.to_csv(info_csv, index=False)
        else:
            print(f"WARNING: take '{smpl_name_1}' not found in info.csv; final_length not written.")
    print("the new length: ", cut_len)


def check_correctness(imu_path, smpl1, smpl2):
    data1 = np.load(smpl1)

    df = pd.read_csv(imu_path)
    pelvis1 = df[df['device'] == 0][['y_gt', 'z_gt', 'x_gt']].to_numpy()

    assert (data1['opt_trans']-pelvis1).sum()==0

    # visualize smpl with optitrack trajectory
    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=data1['poses'][:, 3:], poses_root=data1['poses'][:, :3], trans=data1['opt_trans'], color = (0.3, 0.3, 0.3, 0.8))
    v.scene.add(smpl_seq)

def rotate_90_counterclockwise(trans):
    # around y axis
    R_y_90 = np.array([
        [0,  0, 1],
        [0,  1, 0],
        [-1, 0, 0]
    ])
    return trans @ R_y_90.T
    # because of how numpy is row-major instead of column-major like in textbooks

def process_subject(smpl_name_1):
    sensor_dir = os.path.join(paths.imu_uwb_opt_processed_data, smpl_name_1)
    imu_path = os.path.join(sensor_dir, 'imu_60hz.csv')

    if not os.path.exists(imu_path):
        print(f"[SKIP] imu_60hz.csv not found for {smpl_name_1}")
        return

    xsens_dir = paths.xsens_cut_smpl_dir
    xsens_opt_dir = paths.xsens_opt_dir
    xsens_gt_dir = paths.xsens_gt_dir

    smpl_file = f'{xsens_dir}/{smpl_name_1}.npz'
    if not os.path.exists(smpl_file):
        print(f"[SKIP] SMPL file not found for {smpl_name_1}, looked for {smpl_file}")
        return

    os.makedirs(xsens_opt_dir, exist_ok=True)
    os.makedirs(xsens_gt_dir, exist_ok=True)

    ########################## step 1: GT SMPL trans, sync imu+xsens ##########################

    # Overwrite for testing, default=None
    discard_start = None    # = opt_front from info.csv if available
    discard_end = None      # = opt_back from info.csv if available; default = 1

    # If you notice the peak method is not perfectly aligned, set this
    # positive -> shift SMPL pose forward in contrast to OptiTrack, negative -> backward
    manual_offset_frames_smpl = None

    script_dir = os.path.dirname(os.path.abspath(__file__))
    info_csv = os.path.join(script_dir, "info.csv")
    if os.path.exists(info_csv):
        info = pd.read_csv(info_csv)
        row = info.loc[info['take'] == smpl_name_1]

        if not row.empty:
            if discard_start is None and "opt_front" in info.columns:
                discard_start = int(row["opt_front"].values[0])
            if discard_end is None and "opt_end" in info.columns:
                discard_end = int(row["opt_end"].values[0])
            if manual_offset_frames_smpl is None and "manual_offset" in info.columns:
                manual_offset_frames_smpl = int(row["manual_offset"].values[0])

    if manual_offset_frames_smpl is None:
        manual_offset_frames_smpl = 0

    assert discard_start is not None and discard_end is not None, f"need to provide front and back discard frames; provided {discard_start}, {discard_end}"
    assert discard_end > 0 and discard_start >=0, "discard frames should be >=0; discard_end should be >0"

    #### Find front and back jump frames ####
    # vis_pelvis(imu_path, joint=0)

    #### initialize SMPL position using optitrack data
    seq_min1 = sync_xsens_opt_df(
        f'{xsens_dir}/{smpl_name_1}.npz',
        imu_path,
        0,
        f'{xsens_opt_dir}/{smpl_name_1}.npz',
        discard_start,
        -discard_end,
        manual_offset_frames_smpl=manual_offset_frames_smpl,
    )
    # vis_smpl_front(f'{xsens_opt_dir}/{smpl_name_1}.npz')
    # vis_smpl_back(f'{xsens_opt_dir}/{smpl_name_1}.npz')

    # ########################## step 2: sync both SMPL and sync OptiTrack ##########################
    sync_all(imu_path, f'{xsens_opt_dir}/{smpl_name_1}.npz', seq_min1, info_csv, smpl_name_1)

    # Load data and visualize pelvis trajectories using SMPL
    data = np.load(f'{xsens_opt_dir}/{smpl_name_1}.npz')
    xsens_trans = data["trans"]
    opt_trans = data["opt_trans"]
    opt_trans = rotate_90_counterclockwise(opt_trans) # Just for visualization; may need multiple turns

    # Show pelvis trajectories - just to confirm correct axis alignment
    # vis_pelvis_trans(opt_trans, data["poses"], color=(0.0, 0.0, 1.0, 0.5)) # Blue = Optitrack
    # vis_pelvis_trans(xsens_trans, data["poses"], color=(1.0, 0.0, 0.0, 0.5)) #  Red = SMPL

    # Save the rotated data
    out_data = dict(data)
    out_data["trans"] = xsens_trans
    out_data["opt_trans"] = opt_trans
    np.savez(f'{xsens_gt_dir}/{smpl_name_1}.npz', **out_data)
    print("Saved new data.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir-eval", action="store_true",
                        help="If set, run synchronization for all subjects in raw IMU directory")
    parser.add_argument("--no-view", action="store_true",
                        help="If set, do not launch the viewer for visualization")
    args = parser.parse_args()
    if args.dir_eval: args.no_view = True

    if not args.no_view: v = Viewer()
    smpl_layer = SMPLLayer(model_type="smpl", gender=settings.gender, device=C.device)

    if args.dir_eval:
        raw_root = paths.imu_uwb_opt_raw_data
        subjects = sorted([
            d for d in os.listdir(raw_root)
            if os.path.isdir(os.path.join(raw_root, d))
        ])

        print(f"Running directory evaluation on {len(subjects)} subjects")
        for subj in subjects:
            print(f"=== Processing {subj} ===")
            try:
                process_subject(subj)
            except Exception as e:
                print(f"[ERROR] Failed on {subj}: {e}")
    else:
        process_subject(paths.current_subject_folder)

    if not args.no_view: 
        v.playback_fps = 60.0
        v.run_animations = True
        print("Visualizing result.")
        v.run()