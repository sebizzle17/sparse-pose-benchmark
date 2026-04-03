'''
This is the code to get the index of the SMPL vertices

The new vertics position we got for lr wrist, lr knee, head, root
new_vi_ = torch.tensor([1961, 5424, 1067, 4553, 457, 3021])

'''

import articulate as art
import torch
import numpy as np

from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.renderables.spheres import Spheres
from aitviewer.viewer import Viewer

body_model = art.ParametricModel('data/basicmodel_m_lbs_10_207_0_v1.0.0.pkl')
vi_mask = torch.tensor([1961, 5424, 1176, 4662, 411, 3021]) # lr wrist, lr knee, head, root
ji_mask = torch.tensor([18, 19, 4, 5, 15, 0])   # lr elbow, lr knee, head, root


C.update_conf({"smplx_models": "body_model", "window_type": "pyglet"})

smpl_layer = SMPLLayer(model_type="smpl", gender='neutral', device=C.device)




v = Viewer()

pose_body = np.zeros((1, 69))
pose_root = np.zeros((1, 3))
smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=pose_body, poses_root=pose_root)
v.scene.add(smpl_seq)

# create a seqeunce of point :
# spheres = Spheres(positions=smpl_seq.vertices[0].reshape(6890,3), radius=0.005)
# v.scene.add(spheres)


# check for partial vertices
# bg = 0
# verts = smpl_seq.vertices[0][bg:bg+3000]
# for idx, pos in enumerate(verts):
#     sphere = Spheres(positions=pos.reshape(1,-1), name=str(bg+idx), radius=0.005)
#     v.scene.add(sphere)


# validate
new_vi_ = torch.tensor([1961, 5424, 1067, 4553, 457, 3021])
name_ = ("lh", "rh", "lk", "rk", "h", "r")
verts = smpl_seq.vertices[0]
for a, b in zip(new_vi_, name_):
    sphere = Spheres(positions=verts[a].reshape(1,-1), name=b, radius=0.005)
    v.scene.add(sphere)

v.playback_fps = 20
v.run_animations = True
v.run()


