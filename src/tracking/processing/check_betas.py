import numpy as np
import os
import pandas as pd
from tqdm import tqdm
import torch
import articulate as art
import pyarrow.parquet as pq
import glob
import ast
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
C.update_conf({"smplx_models": "body_model", "window_type": "pyglet"})
smpl_layer = SMPLLayer(model_type="smpl", gender='male', device=C.device)


body_model = art.ParametricModel('data/basicmodel_m_lbs_10_207_0_v1.0.0.pkl')


def get_shape(csv_file):
    df = pd.read_csv(csv_file, skipinitialspace=True)
    df["Beta"] = df["Beta"].apply(ast.literal_eval)
    name_to_beta = df.set_index('name').to_dict(orient='index')
    return name_to_beta

v = Viewer()

name_to_beta = get_shape('shape.csv')

i = 0 
for name in name_to_beta:
    i += 0.5
    beta = np.array(name_to_beta[name]['Beta']).reshape(1, -1)
    print(name, " ", beta)
    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=np.zeros((1,69)),  poses_root=np.zeros((1,3)), trans=np.array((i, 0, 0)).reshape(1, -1), betas = beta, name=name)
    v.scene.add(smpl_seq)

v.playback_fps = 60.0
v.run_animations = True
v.run()