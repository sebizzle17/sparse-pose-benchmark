# find the correct translation to use: minimize the uwb error
# 1. use the xsens translation
# 2. use the optitrack translation
# 3. add offset to optitrack translation
import os
import numpy as np
from tqdm import tqdm
import glob
import vis_utils as vl
import random
import torch
import articulate as art
from scipy.spatial.transform import Rotation as R

file_paths = sorted(glob.glob(os.path.join('data/processed', '*/*.npz')))
# random.shuffle(file_paths)

body_model = art.ParametricModel('data/basicmodel_m_lbs_10_207_0_v1.0.0.pkl', device=torch.device('cuda'))
# vi_mask = torch.tensor([1961, 5424, 1176, 4662, 457, 3021]) # lr wrist, lr knee, head, root 
new_vi_mask = torch.tensor([1961, 5424, 1067, 4553, 457, 3021]) # "lh", "rh", "lk", "rk", "h", "r"
shape = torch.tensor(np.zeros((1, 10)), dtype=torch.float32)

def FK(tran, pose, beta=torch.zeros((1, 10))):

    pose = torch.tensor(np.asarray(pose, np.float32)).view(-1, 24,3)
    p1 = art.math.axis_angle_to_rotation_matrix(pose).view(-1, 24, 3, 3).cuda()
    beta = torch.tensor(np.asarray(beta, np.float32)).view(-1, 10).cuda()
    syn_grot, syn_joint, syn_vert = body_model.forward_kinematics(p1, beta, torch.tensor(np.asarray(tran, np.float32)).cuda() , calc_mesh=True)
    
    return syn_grot.cpu(), syn_joint.cpu(), syn_vert.cpu()

def calculate_UWB_error(uwb, opt_uwb):
    
    # calculate the UWB error: 
    UWB_ERROR = uwb - opt_uwb

    print("======== UWB error =========")
    # print("Intra:")
    ######## Intra-person UWB error ########
    intra_UWB = np.concatenate((UWB_ERROR[:, :6, :6], UWB_ERROR[:, 6:, 6:]), axis=0)
    intra_UWB_mu = np.mean(intra_UWB, axis=0)
    intra_UWB_std = np.std(intra_UWB, axis=0)

    # print(f"mu:  {intra_UWB_mu.min():.2f}, {intra_UWB_mu.max():.2f}")
    # print(f"std: {intra_UWB_std.max():.2f}")
    # print("intra_UWB_mu:")
    # print(intra_UWB_mu)
    # print("intra_UWB_std:")
    # print(intra_UWB_std)
    # print()

    print("Inter:")
    ######## Inter-person UWB error ########
    inter_UWB = UWB_ERROR[:, :6, 6:]
    inter_UWB_mu = np.mean(inter_UWB, axis=0)
    inter_UWB_std = np.std(inter_UWB, axis=0)

    print(f"mu:  {inter_UWB_mu.min():.2f}, {inter_UWB_mu.max():.2f}")
    print(f"std: {inter_UWB_std.min():.2f}, {inter_UWB_std.max():.2f}")
    print("inter_UWB_mu:")
    print(inter_UWB_mu)
    print("inter_UWB_std:")
    print(inter_UWB_std)
    print("================================")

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

list_UWB = []
list_opt_UWB = []
list_syn_UWB = [] 

for npz_fname in tqdm(file_paths):

    with np.load(npz_fname) as npz_file:
        npz_dict = {key: npz_file[key] for key in npz_file}

    # print("length: ", npz_dict['pose1'].shape[0])

    pose1 = npz_dict['pose1']                # N,72
    tran1 = npz_dict['tran1']                # N,3
    pose2 = npz_dict['pose2']
    tran2 = npz_dict['tran2']
    
    rot = npz_dict['rot']                    # N,12,3,3
    acc = npz_dict['acc']                    # N,12,3
    uwb = npz_dict['uwb']                    # N,12,12

    # Optitrack
    opt_rot = npz_dict['opt_rot']
    opt_acc = npz_dict['opt_acc']
    opt_uwb = npz_dict['opt_uwb']  

    # Synthetic
    syn_rot = npz_dict['syn_rot']
    syn_acc = npz_dict['syn_acc']
    syn_uwb = npz_dict['syn_uwb']  

    # positions
    opt_pos = npz_dict['opt_pos']
    syn_pos = npz_dict['syn_pos']

    beta1 = npz_dict['beta1']
    beta2 = npz_dict['beta2']

    '''
    #### first make sure synthetic are the same as optitrack values
    vl.vis_uwb(opt_uwb, syn_uwb, "OptiTrack", "Synthetic")
    vl.vis_acc2(opt_acc, syn_acc, "OptiTrack", "Synthetic") 
    vl.vis_angle(opt_rot, syn_rot)


    ## comapre the sensor readings and synthetic
    vl.vis_uwb(uwb, syn_uwb, "Reading", "Synthetic")
    vl.vis_acc2(acc, syn_acc, "Reading", "Synthetic")
    vl.vis_angle(rot, syn_rot)

    vl.vis_smpl(pose1,tran1, pose2, tran2, syn_pos, syn_rot, rot)

    vl.vis_smpl(pose1,tran1, pose2, tran2, syn_pos, syn_rot, rot, beta1, beta2)
    '''



    # tran1 = opt_pos[:, 5]
    # tran2 = opt_pos[:, 11]

    # for i in range(pose1.shape[0]):
    #     root_axis_angle = pose1[i, :3]  # Extract the root joint (pelvis) axis-angle for this frame
        
    #     # Get the forward direction based on the root orientation
    #     forward_direction = get_forward_direction(root_axis_angle)
        
    #     # Offset the pelvis by moving it ? unit forward in the facing direction
    #     tran1[i] = tran1[i] - 0.2* forward_direction  # Move 0.05 meter forward
   
    # # syn_grot1, syn_joint1, syn_vert1 = FK(tran1, pose1)
    # # syn_grot2, syn_joint2, syn_vert2 = FK(tran2, pose2)

    # syn_grot1, syn_joint1, syn_vert1 = FK(tran1, pose1, beta1)
    # syn_grot2, syn_joint2, syn_vert2 = FK(tran2, pose2, beta2)

    # syn_vert_pos = torch.cat((syn_vert1[:, new_vi_mask], syn_vert2[:, new_vi_mask]), dim=1)
    # syn_uwb = torch.cdist(syn_vert_pos,syn_vert_pos).numpy() # N, 12, 12

    # list_UWB.append(uwb)
    # list_opt_UWB.append(opt_uwb)
    # list_syn_UWB.append(syn_uwb)

    vl.vis_smpl(pose1,tran1, pose2, tran2, syn_pos, syn_rot, rot, beta1, beta2)


np.set_printoptions(precision=2, suppress=True)

uwb = np.concatenate(list_UWB, axis=0) 
opt_uwb = np.concatenate(list_opt_UWB, axis=0)
syn_uwb = np.concatenate(list_syn_UWB, axis=0)

print("uwb and optitrack -------------------")
calculate_UWB_error(uwb, opt_uwb) 
'''
intra_UWB_std:
[[0.   0.13 0.11 0.1  0.07 0.07]
 [0.13 0.   0.13 0.14 0.09 0.09]
 [0.11 0.13 0.   0.06 0.06 0.02]
 [0.1  0.14 0.06 0.   0.06 0.03]
 [0.07 0.09 0.06 0.06 0.   0.03]
 [0.07 0.09 0.02 0.03 0.03 0.  ]]

inter_UWB_std:
[[0.33 0.32 0.27 0.25 0.25 0.28]
 [0.3  0.27 0.24 0.23 0.24 0.27]
 [0.3  0.26 0.29 0.26 0.21 0.25]
 [0.24 0.23 0.25 0.23 0.19 0.23]
 [0.28 0.25 0.21 0.2  0.26 0.25]
 [0.28 0.27 0.26 0.23 0.26 0.28]]

'''

print("uwb and synthetic -------------------")
calculate_UWB_error(uwb, syn_uwb) 

'''
intra_UWB_std:
[[0.   0.13 0.11 0.11 0.08 0.09]
 [0.13 0.   0.13 0.13 0.09 0.1 ]
 [0.11 0.13 0.   0.06 0.07 0.03]
 [0.11 0.13 0.06 0.   0.07 0.03]
 [0.08 0.09 0.07 0.07 0.   0.05]
 [0.09 0.1  0.03 0.03 0.05 0.  ]]

inter_UWB_std:
[[0.4  0.38 0.34 0.31 0.32 0.35]
 [0.36 0.34 0.3  0.31 0.3  0.33]
 [0.37 0.32 0.38 0.35 0.27 0.32]
 [0.32 0.3  0.34 0.32 0.25 0.29]
 [0.34 0.3  0.26 0.25 0.33 0.31]
 [0.36 0.33 0.33 0.3  0.32 0.35]]
'''

breakpoint()