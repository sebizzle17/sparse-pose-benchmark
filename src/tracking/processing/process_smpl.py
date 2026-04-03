'''
given bvh file exported from Xsens MotionCloud
this python script obtain the SMPL sequence
also cut the front and back so it start and end with the highest jump
'''
import numpy as np
import os

from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer

from config import paths

import pandas as pd

# C.update_conf({"smplx_models": "body_model"})
smpl_layer = SMPLLayer(device=C.device)
v = Viewer()

def visualize(npz_path=None, front_idx=0, back_idx=-1, front=True):
    data = np.load(npz_path)
    poses = data['poses'][front_idx:back_idx]
    trans = data['trans'][front_idx:back_idx]
    
    print(f'sequence length: {poses.shape[0]}')
    if poses.shape[0] > 10000:
        # if sequence too long, aitviewer has trouble visualizing
        print("Warning: sequence too long, only visualize (first/last) 10000 frames")

        # first 10000
        if front:
            poses = poses[:10000]
            trans = trans[:10000]

        # # last 10000
        if not front:
            poses = poses[-10000:]
            trans = trans[-10000:]
    
    if trans[:,1].mean() > 10:
        trans /=100
        breakpoint()
        print("should change the centimeters to meters!!!!")

    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=poses[:, 3:], poses_root=poses[:, :3], trans=trans)
    v.scene.add(smpl_seq)

def cut_smpl(npz_path, save_path, front_idx, back_idx):
    '''remove not-usable front and back segments'''
    data = np.load(npz_path)
    pose = data['poses'][front_idx:back_idx]
    tran = data['trans'][front_idx:back_idx]
    
    # need to cut the front and back to get the hight point
    front_index = np.argmax(tran[:1000, 1])
    pose = pose[front_index:]
    tran = tran[front_index:]
    # back !!!
    back_index = np.argmax(tran[-1000:, 1])
    pose = pose[:-(1000-back_index)]
    tran = tran[:-(1000-back_index)]
    print(f'the length after the cut: {tran.shape[0]}')

    # normalize the start position
    tran[:, [0,2]] -= tran[0, [0,2]]

    if tran[:,1].mean() > 10:
        tran /=100
        breakpoint()
        print("should change the centimeters to meters!!!!")

    out_data = {"poses": pose, 
                "trans": tran,
                "mocap_framerate": data["mocap_framerate"]}
    np.savez(save_path, **out_data)

    print(f"data saved to {save_path}")


############################## step 1: visualize original smpl files ##############################

smpl_dir = paths.xsens_smpl_dir
cut_dir = paths.xsens_cut_smpl_dir
os.makedirs(cut_dir, exist_ok=True)

### change the name:
person_1 = paths.current_subject_folder
raw_smpl_1 = os.path.join(smpl_dir, person_1)+ '.npz'
cut_smpl_1 = os.path.join(cut_dir, person_1)+ '.npz'

script_dir = os.path.dirname(os.path.abspath(__file__))
info_csv = os.path.join(script_dir, "info.csv")

# Overwrite for testing, default=None
front_discard_frames = None
back_discard_frames = None

if os.path.exists(info_csv):
    info = pd.read_csv(info_csv)
    row = info.loc[info['take'] == person_1]

    if not row.empty:
        if front_discard_frames is None and "cut_front" in info.columns:
            front_discard_frames = int(row["cut_front"].values[0])
        if back_discard_frames is None and "cut_back" in info.columns:
            back_discard_frames = int(row["cut_back"].values[0])

assert front_discard_frames is not None and back_discard_frames is not None, "need to provide front and back discard frames"

assert front_discard_frames >= 0, "non-negative frames"
assert back_discard_frames > 0, "Provide >0 frames, =1 recommended for testing"

############################## step 2: visualize cleaner segments ##############################

visualize(raw_smpl_1, front_discard_frames, -back_discard_frames, front=True)
visualize(raw_smpl_1, front_discard_frames, -back_discard_frames, front=False)

############################## step 2: cut front and back of the jump ##############################

cut_smpl(raw_smpl_1, cut_smpl_1, front_discard_frames, -back_discard_frames)

# visualize(cut_smpl_1, front=True)
# visualize(cut_smpl_1, front=False)

##############################

v.playback_fps = 60.0
v.run_animations = True
v.run()