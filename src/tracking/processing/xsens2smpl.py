'''
given bvh file exported from Xsens MotionCloud
this python script obtain the SMPL sequence
'''
import torch 
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm
import numpy as np
import os
import glob
from config import paths

BVH_TO_SMPL = [0, 19, 15, 1, 20, 16, 3, 21, 17, 4, 18, 
                22, 5, 11, 7, 6, 12, 8, 13, 9, 14, 10]
R_bvh = lambda angles: R.from_euler('YXZ', angles, degrees=True)

class PoseParser:
    def __init__(self, bvh_path, save_path):
        # transform the xsens bvh file to SMPL in npz file  
        self.bvh_path = bvh_path
        self.save_path = save_path

        print(f'reading bvh file {bvh_path}')
        self.bvh_to_poses()
        self.export()
    
    def bvh_to_poses(self):
        filepath = os.path.join(self.bvh_path)
        with open(filepath) as f:
            lines = f.readlines()

        joint_lines = []
        while lines:
            line = lines.pop(0)
            tokens = line.strip().split()
            key = tokens[0]
            if key == 'HIERARCHY': continue
            elif key == 'MOTION': continue
            elif key == 'Frames:':
                frame_number = int(tokens[-1])
                continue
            elif key == 'Frame':  # frame time
                self.frame_time = float(tokens[-1])
                frames = lines
                break
            else:
                joint_lines.append(tokens)

        poses = torch.zeros((frame_number, 24, 3))  # n x 24 x 3
        trans = torch.zeros((frame_number, 3))

        for i, frame in enumerate(tqdm(frames)):
            motion_data = list(map(float, frame.strip().split()))

            # read the root translation
            # apply frame transformation here if needed
            trans[i] = torch.tensor(motion_data[:3])
            
            # read the joint motion data
            motion_data = motion_data[3:]
            for bvh_i, smpl_i in enumerate(BVH_TO_SMPL):
                r = R_bvh(motion_data[smpl_i*3:smpl_i*3+3])
                pr = r.as_rotvec()
                poses[i, bvh_i] = torch.tensor(pr)

        poses = poses.reshape(-1, 72)

        self.poses = poses[1:] # discard the first frame, translation problem
        self.trans = trans[1:]
  
    def export(self):
        out_data = {"poses": self.poses.detach().cpu().numpy(), 
                    "trans": self.trans.detach().cpu().numpy(),
                    "mocap_framerate": int(1./self.frame_time)}
        
        np.savez(self.save_path, **out_data)

        print(f"data saved to {self.save_path}")

############################## step 1: bvh to npz ##############################
bvh_dir = paths.xsens_bvh_dir
npz_dir = paths.xsens_smpl_dir

os.makedirs(npz_dir, exist_ok=True)
if not os.path.exists(bvh_dir):
    print("no bvh dir found")
    exit()

"""only need to run once!!! process all bvh files in the folder, save to /raw_smpl/ """
print("Converting bvh files to smpl npz files...")
for bvh_file in glob.glob(os.path.join(bvh_dir, '*.bvh')):
    print(f'Processing {bvh_file}')
    npz_path = bvh_file.replace(bvh_dir, npz_dir).replace('.bvh', '.npz')
    if os.path.exists(npz_path): 
        print(f'< ==== already have {npz_path}, skip it ==== >')
        continue
    parser = PoseParser(bvh_file, npz_path)
