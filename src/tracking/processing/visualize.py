import os
import numpy as np
from tqdm import tqdm
import glob
import vis_utils as vl
import random

file_paths = sorted(glob.glob(os.path.join('data/processed', '*/*.npz')))
random.shuffle(file_paths)

for npz_fname in tqdm(file_paths):
    print(npz_fname)

    with np.load(npz_fname) as npz_file:
        npz_dict = {key: npz_file[key] for key in npz_file}

    # print("length: ", npz_dict['pose1'].shape[0])

    pose1 = npz_dict['pose1']                # N,72
    tran1 = npz_dict['tran1']                # N,3
    pose2 = npz_dict['pose2']
    tran2 = npz_dict['tran2']
    beta1 = npz_dict['beta1']
    beta2 = npz_dict['beta2']
    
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
    

    #### first make sure synthetic are the same as optitrack values
    vl.vis_uwb(opt_uwb, syn_uwb, "OptiTrack", "Synthetic")
    vl.vis_acc2(opt_acc, syn_acc, "OptiTrack", "Synthetic") 
    vl.vis_angle(opt_rot, syn_rot)


    ## comapre the sensor readings and synthetic
    vl.vis_uwb(uwb, syn_uwb, "Reading", "Synthetic")
    vl.vis_acc2(acc, syn_acc, "Reading", "Synthetic")
    vl.vis_angle(rot, syn_rot)

    vl.vis_smpl(pose1,tran1, pose2, tran2, syn_pos, syn_rot, rot, beta1, beta2)
