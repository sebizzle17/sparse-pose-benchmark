import os
import pickle as pkl
import torch
import numpy as np

from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.rigid_bodies import RigidBodies
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer

# === configuration ===
subset_start = 10  # Change this to shift which n sequences are loaded
subset_size = 5
PROJECT_ROOT = os.path.abspath(os.getcwd())


# === Configuration ===
C.update_conf({
    "smplx_models": os.path.join(PROJECT_ROOT, "data/smplx_models"),
})

data_dir = os.path.join(PROJECT_ROOT, "data/DIP_TotalCapture")
subjects = sorted([f for f in os.listdir(data_dir) if f.endswith(".pkl")])
offset_distance = 1.5  # spacing between sequences

# === Viewer and SMPL setup ===
v = Viewer()
v.playback_fps = 60.0
smpl_layer = SMPLLayer(model_type="smpl", gender="male", device=C.device)

print(f"Found {len(subjects)} TC sequences.")

for idx, file in enumerate(subjects[subset_start:subset_start + subset_size]):
    file_path = os.path.join(data_dir, file)
    print(f"Loading {file_path}")

    with open(file_path, "rb") as f:
        data = pkl.load(f, encoding="latin1")

    oris = data["ori"]
    poses = data["gt"]

    # Align length
    if oris.shape[0] < poses.shape[0]:
        poses = poses[:oris.shape[0]]
    elif oris.shape[0] > poses.shape[0]:
        oris = oris[:poses.shape[0]]

    poses = torch.from_numpy(poses).float().to(C.device)
    oris = torch.from_numpy(oris).float().to(C.device)
    betas = torch.zeros((poses.shape[0], 10)).float().to(C.device)

    # Forward to get joints
    with torch.no_grad():
        _, joints = smpl_layer(
            poses_body=poses[:, 3:],
            poses_root=poses[:, :3],
            betas=betas,
        )

    joint_idxs = [18, 19, 4, 5, 15, 0]  # standard sensor mapping
    rbs = RigidBodies(
        joints[:, joint_idxs].cpu().numpy(),
        oris[:, :len(joint_idxs)].cpu().numpy()
    )
    offset_np = np.array([offset_distance * (subset_start + idx), 0.0, 0.0])[None, None, :]
    rbs.rb_pos = rbs.rb_pos + offset_np
    rbs.redraw()
    

    smpl_seq = SMPLSequence(
        poses_body=poses[:, 3:],
        poses_root=poses[:, :3],
        smpl_layer=smpl_layer
    )
    smpl_seq.mesh_seq.color = smpl_seq.mesh_seq.color[:3] + (0.5,)
    offset = torch.tensor([offset_distance * (subset_start + idx), 0.0, 0.0], device=smpl_seq.trans.device)
    smpl_seq.trans = smpl_seq.trans + offset
    smpl_seq.redraw()

    v.scene.add(smpl_seq)
    v.scene.add(rbs)

# === Run viewer ===
v.run()
