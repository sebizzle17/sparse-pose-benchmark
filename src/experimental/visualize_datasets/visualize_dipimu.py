import os
import pickle as pkl
import torch
import numpy as np

from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.rigid_bodies import RigidBodies
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer

# === Configuration ===
PROJECT_ROOT = os.path.abspath(os.getcwd())
C.update_conf({
    "smplx_models": os.path.join(PROJECT_ROOT, "data", "smplx_models"),
})

dip_dir = os.path.join(PROJECT_ROOT, "data", "DIP_IMU")
SELECT_SUBJECT = "s_01"
all_sensors = True
gender = "male" if SELECT_SUBJECT != "s_06" else "female"
offset_distance = 1.5  # spacing between sequences

# === Viewer and SMPL setup ===
v = Viewer()
v.playback_fps = 30.0
smpl_layer = SMPLLayer(model_type="smpl", gender=gender, device=C.device)

# === Load selected subject ===
subj_path = os.path.join(dip_dir, SELECT_SUBJECT)
motion_files = sorted([f for f in os.listdir(subj_path) if f.endswith(".pkl")])
print(f"Found {len(motion_files)} motion files for subject {SELECT_SUBJECT}.")

for idx, motion_file in enumerate(motion_files):
    motion_path = os.path.join(subj_path, motion_file)
    print(f"Loading {motion_path}")

    with open(motion_path, "rb") as f:
        data = pkl.load(f, encoding="latin1")

    oris = torch.from_numpy(data["imu_ori"][::2]).float().to(C.device)
    poses = torch.from_numpy(data["gt"][::2]).float().to(C.device)
    betas = torch.zeros((poses.shape[0], 10)).float().to(C.device)

    # Forward pass to get joint positions
    with torch.no_grad():
        _, joints = smpl_layer(
            poses_body=poses[:, 3:],
            poses_root=poses[:, :3],
            betas=betas,
        )

    # Sensor-to-joint mapping
    joint_idxs = [15, 12, 0, 13, 14, 16, 17, 20, 21, 1, 2, 4, 5, 22, 23, 10, 11]
    sensor_sub_idxs = [7, 8, 11, 12, 0, 2] if not all_sensors else list(range(len(joint_idxs)))

    # Create renderables
    rbs = RigidBodies(
        joints[:, joint_idxs][:, sensor_sub_idxs].cpu().numpy(),
        oris[:, sensor_sub_idxs].cpu().numpy()
    )
    offset_np = np.array([offset_distance * idx, 0.0, 0.0])[None, None, :]
    rbs.rb_pos = rbs.rb_pos + offset_np
    rbs.redraw()
    
    smpl_seq = SMPLSequence(
        poses_body=poses[:, 3:],
        poses_root=poses[:, :3],
        smpl_layer=smpl_layer
    )
    smpl_seq.mesh_seq.color = smpl_seq.mesh_seq.color[:3] + (0.5,)
    offset = torch.tensor([offset_distance * idx, 0.0, 0.0], device=smpl_seq.trans.device)
    smpl_seq.trans = smpl_seq.trans + offset
    smpl_seq.redraw()

    v.scene.add(smpl_seq)
    v.scene.add(rbs)

# === Run viewer ===
v.run()