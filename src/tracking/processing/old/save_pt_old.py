'''
Read the saved .npz files and save to .pt files 
following DIP fasion
'''
import numpy as np
import os
from tqdm import tqdm

import articulate as art
import torch
import os
import numpy as np
from tqdm import tqdm
import glob

body_model = art.ParametricModel('data/basicmodel_m_lbs_10_207_0_v1.0.0.pkl')
vi_mask = torch.tensor([1961, 5424, 1176, 4662, 457, 3021]) # lr wrist, lr knee, head, root  (use 457 instead of 411 for the back of the head)
ji_mask = torch.tensor([18, 19, 4, 5, 15, 0])   # lr elbow, lr knee, head, root

def _syn_acc(v, smooth_n=4):
    r"""
    Synthesize accelerations from vertex positions.
    """
    mid = smooth_n // 2
    acc = torch.stack([(v[i] + v[i + 2] - 2 * v[i + 1]) * 3600 for i in range(0, v.shape[0] - 2)])
    acc = torch.cat((torch.zeros_like(acc[:1]), acc, torch.zeros_like(acc[:1])))
    if mid != 0:
        acc[smooth_n:-smooth_n] = torch.stack(
            [(v[i] + v[i + smooth_n * 2] - 2 * v[i + smooth_n]) * 3600 / smooth_n ** 2
             for i in range(0, v.shape[0] - smooth_n * 2)])
    return acc


def _compute_imu_local_offset(j_pos_glb,v_pos_glb,j_ori_glb):
    """
    Compute local offset between imu_placement and the corresponding joint position
    
    """
    r_glb = (j_pos_glb[:, ji_mask] - v_pos_glb[:,vi_mask])
    j_ori_glb = j_ori_glb[:, ji_mask]
    r_local_mean = torch.einsum('bij,bijk->bik', r_glb, j_ori_glb).mean(dim=0)
    return r_local_mean # 6,3


file_paths = sorted(glob.glob(os.path.join('data/processed_chunk3k', '*.npz')))

out_pose1, out_tran1, out_pose2, out_tran2, out_vrot, out_vacc, out_offset, out_uwb = [], [], [], [], [], [], [], []
out_vrot1, out_vacc1, out_vrot2, out_vacc2 , out_uwb1, out_uwb2 = [], [], [], [], [], []
out_joint1, out_joint2 = [], []

for npz_fname in tqdm(file_paths):
    
    # only save test.pt
    if "2024_10_14" not in npz_fname:# and "2024_10_16" not in npz_fname:
        continue

    cdata = np.load(npz_fname)         
    pose1 = torch.tensor(np.asarray(cdata['pose1'], np.float32)).view(-1, 24,3) # N,24,3
    tran1 = torch.tensor(np.asarray(cdata['tran1'], np.float32))                # N,3
    pose2 = torch.tensor(np.asarray(cdata['pose2'], np.float32)).view(-1, 24,3)
    tran2 = torch.tensor(np.asarray(cdata['tran2'], np.float32))
    rot = torch.tensor(np.asarray(cdata['rot'] , np.float32))                   # N,12,3,3
    acc = torch.tensor(np.asarray(cdata['acc'] , np.float32))                   # N,12,3
    gt_rot = torch.tensor(np.asarray(cdata['gt_rot'], np.float32))              # N,12,3,3
    gt_pos = torch.tensor(np.asarray(cdata['gt_pos'], np.float32))              # N,12,3
    uwb = torch.tensor(np.asarray(cdata['uwb'], np.float32))                    # N,12,12

    # compute offset
    # p = art.math.axis_angle_to_rotation_matrix(pose1).view(-1, 24, 3, 3)
    # grot, joint, vert = body_model.forward_kinematics(p, None, tran1, calc_mesh=True)
    # offset = _compute_imu_local_offset(joint, vert, grot)

    ### synthetic ###
    p = art.math.axis_angle_to_rotation_matrix(pose1).view(-1, 24, 3, 3)
    syn_grot1, syn_joint1, syn_vert1 = body_model.forward_kinematics(p, None, tran1 , calc_mesh=True)
    offset = _compute_imu_local_offset(syn_joint1, syn_vert1, syn_grot1)

    p2 = art.math.axis_angle_to_rotation_matrix(pose2).view(-1, 24, 3, 3)
    syn_grot2, syn_joint2, syn_vert2 = body_model.forward_kinematics(p2, None, tran2, calc_mesh=True)
    #########

    # concatenate both people
    verts12 = torch.cat((syn_vert1[:, vi_mask], syn_vert2[:, vi_mask]), dim=1)
    
    syn_uwb = torch.cdist(verts12,verts12) # N, 12, 12
    sync_acc = _syn_acc(verts12)
    sync_rot =  torch.cat((syn_grot1[:, ji_mask], syn_grot2[:, ji_mask]), dim=1)

    # gt_acc = _syn_acc(gt_pos)

    ################################################
    chunk_size = 300
    out_pose1.append(pose1.clone()[:chunk_size])  # N, 24, 3
    out_tran1.append(tran1.clone()[:chunk_size])  # N, 3
    out_pose2.append(pose2.clone()[:chunk_size])  # N, 24, 3
    out_tran2.append(tran2.clone()[:chunk_size])  # N, 3

    out_vacc.append(sync_acc.clone()[:chunk_size])  # N, 12, 3  IMU is on l/r wrist
    out_vrot.append(sync_rot.clone()[:chunk_size])  # N, 12, 3, 3 IMU measures the orientation of l/r elbow
    out_uwb.append(syn_uwb.clone()[:chunk_size])
    out_offset.append(offset.clone()[:chunk_size])

    out_vrot1.append(sync_rot[:,:6].clone()[:chunk_size])
    out_vrot2.append(sync_rot[:,-6:].clone()[:chunk_size])
    out_vacc1.append(sync_acc[:, :6].clone()[:chunk_size])
    out_vacc2.append(sync_acc[:, -6:].clone()[:chunk_size])
    out_uwb1.append(syn_uwb[:, :6, :6].clone()[:chunk_size])
    out_uwb2.append(syn_uwb[:, -6:, -6:].clone()[:chunk_size])
    # out_joint1.append(joint1[:, :24].contiguous().clone())
    # out_joint2.append(joint2[:, :24].contiguous().clone())

    ####################################################################################

dir = "test_syn_300"
os.makedirs(f"data/{dir}/person1", exist_ok=True)
os.makedirs(f"data/{dir}/person2", exist_ok=True)
torch.save({'acc': out_vacc1, 'ori': out_vrot1, 'pose': out_pose1, 'tran': out_tran1, "vuwb":out_uwb1,"offset":out_offset[0]}, os.path.join(f"data/{dir}/person1", "test.pt"))
torch.save({'acc': out_vacc2, 'ori': out_vrot2, 'pose': out_pose2, 'tran': out_tran2, "vuwb":out_uwb2,"offset":out_offset[0]}, os.path.join(f"data/{dir}/person2", "test.pt"))
torch.save(out_uwb, os.path.join(os.path.join(f"data/{dir}"), 'vuwb_2human12.pt'))


#  seems good: 2024_10_16-11_45_44_0.npz (long but good) 10-23-16-44
#  2024_10_14-11_27_10_1 28220 mean 0.8
#  the rotation of the second person head is not good.

#  seems  drift a lot: 2024_10_16-12_00_57_1.npz 2024_10_14-11_49_11_1.npz  [2024_10_16-11_29_34_1.npz] [2024_10_23-16_44_54_2] 2024_10_23-17_00_41_1.npz