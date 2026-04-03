import numpy as np
import os
import pandas as pd


from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer
from config import paths
from config import settings
import torch

def vis_smpl_window(smpl_path, start_idx, end_idx, show_back):
    data = np.load(smpl_path)
    if end_idx is None:
        end_idx = data['poses'].shape[0]

    poses = data['poses'][start_idx:end_idx]
    trans = data['trans'][start_idx:end_idx]

    if poses.shape[0] > 10000:
        # if sequence too long, aitviewer has trouble visualizing
        if not show_back:
            poses = poses[:10000]
            trans = trans[:10000]
        if show_back:
            poses = poses[-10000:]
            trans = trans[-10000:]
    
    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=poses[:, 3:], poses_root=poses[:, :3], trans=trans)
    v.scene.add(smpl_seq)


if __name__ == "__main__":
    xsens_gt_dir = paths.xsens_gt_dir
    subject_name = paths.current_subject_folder
    subject_smpl_file = f'{xsens_gt_dir}/{subject_name}.npz'
    print(f"Visualizing subject: {subject_name}")

    # Set window when the T-Pose happens and is stable.
    # Can be at anywhere in sequence. Get 1-2 seconds of data if possible.
    # end_idx=None means till the end of the sequence.
    # Can set negative indices to count from the end.
    # Copy these values when satisfied to the info.csv for future reference.
    start_idx = None
    end_idx   = None
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    info_csv = os.path.join(script_dir, "info.csv")

    if os.path.exists(info_csv):
        info = pd.read_csv(info_csv)
        row = info.loc[info['take'] == subject_name]

        if not row.empty:
            if start_idx is None and "calib_front" in info.columns:
                start_idx = int(row["calib_front"].values[0])
            if end_idx is None and "calib_back" in info.columns:
                end_idx = int(row["calib_back"].values[0])

    assert start_idx is not None and end_idx is not None, "need to provide front and back calibration frames"
    assert not end_idx or abs(end_idx-start_idx) >= 10, "Bro... hold still, range for T-pose is so small - thats called hyperactivity or smth"
    
    v = Viewer()
    smpl_layer = SMPLLayer(model_type="smpl", gender=settings.gender, device=C.device)
    vis_smpl_window(subject_smpl_file, start_idx=start_idx, end_idx=end_idx, show_back=False)

    v.playback_fps = 60.0
    v.run_animations = True
    v.run()


