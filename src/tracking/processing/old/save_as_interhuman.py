'''
Read the saved .npz files and save to .pt files 
following DIP fasion

TODO:
quantitatively check: how good rotation and distances are. 
transform the coordinate systems now.
'''
import numpy as np
import os
import pandas as pd
from tqdm import tqdm

import articulate as art
import torch
import os
import numpy as np
from tqdm import tqdm
import glob
import scipy.spatial.transform as sct


# from aitviewer.configuration import CONFIG as C
# from aitviewer.models.smpl import SMPLLayer
# from aitviewer.renderables.smpl import SMPLSequence
# from aitviewer.renderables.rigid_bodies import RigidBodies
# from aitviewer.renderables.spheres import Spheres
# from aitviewer.viewer import Viewer
# C.update_conf({"smplx_models": "body_model"})
# smpl_layer = SMPLLayer(model_type="smpl", gender='neutral', device=C.device)
# v = Viewer()

body_model = art.ParametricModel('data/basicmodel_m_lbs_10_207_0_v1.0.0.pkl')
vi_mask = torch.tensor([1961, 5424, 1176, 4662, 411, 3021]) # lr wrist, lr knee, head, root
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



out_pose1, out_tran1, out_pose2, out_tran2, out_vrot, out_vacc, out_offset, out_uwb = [], [], [], [], [], [], [], []
out_vrot1, out_vacc1, out_vrot2, out_vacc2 , out_uwb1, out_uwb2 = [], [], [], [], [], []
out_joint1, out_joint2 = [], []

file_paths = sorted(glob.glob(os.path.join('data/processed', '*.npz')))

sum_time = 0
sum_time_1 = 0
sum_time_0_8 = 0
sum_time_0_6 = 0
for npz_fname in tqdm(file_paths):
    try: 
        cdata = np.load(npz_fname)
    except: 
        print("not able to read: ", npz_fname)
        continue
    ### if saving test set?
    if "2024_10_03" not in npz_fname:
        print("not processing: ", npz_fname)
        continue
                    
    pose1 = torch.tensor(np.asarray(cdata['pose1'], np.float32)).view(-1, 24,3) # N,24,3
    tran1 = torch.tensor(np.asarray(cdata['tran1'], np.float32))                # N,3
    pose2 = torch.tensor(np.asarray(cdata['pose2'], np.float32)).view(-1, 24,3)
    tran2 = torch.tensor(np.asarray(cdata['tran2'], np.float32))
    rot = torch.tensor(np.asarray(cdata['rot'] , np.float32))                   # N,12,4
    acc = torch.tensor(np.asarray(cdata['acc'] , np.float32))                   # N,12,3
    gt_rot = torch.tensor(np.asarray(cdata['gt_rot'], np.float32))              # N,12,4
    gt_pos = torch.tensor(np.asarray(cdata['gt_pos'], np.float32))              # N,12,3
    uwb = torch.tensor(np.asarray(cdata['uwb'], np.float32))                    # N,12,12

    # compute offset
    p = art.math.axis_angle_to_rotation_matrix(pose1).view(-1, 24, 3, 3)
    grot, joint1, vert = body_model.forward_kinematics(p, None, tran1, calc_mesh=True)
    offset = _compute_imu_local_offset(joint1, vert, grot)

    p2 = art.math.axis_angle_to_rotation_matrix(pose2).view(-1, 24, 3, 3)
    grot2, joint2, vert2 = body_model.forward_kinematics(p2, None, tran2, calc_mesh=True)

    ############ transform Rot and Acc ############
    # use rotation matrix instead of quaternion
    imu_rotmat = art.math.quaternion_to_rotation_matrix(rot.reshape(-1, 4)) # num*24, 3,3
    
    ### Coordinate Transform: from optitrack to xsens ###
    imu_rotmat = torch.tensor([[[0, 1, 0], [0, 0, 1], [1, 0, 0.]]]) @ imu_rotmat # Transform the world coordinates
    imu_rotmat = imu_rotmat @ torch.tensor([[[0, 0, 1], [1, 0, 0], [0, 1, 0.]]]) # Transform the object coordinates: Multiply from the right
    imu_rotmat = imu_rotmat.view(-1, 12, 3, 3)
    ### Coordinate Transform: optitrack to xsens, gravity ###
    acc = acc[:, :, [1,2,0]]
    acc *= 9.81 # convert an acceleration from g (the gravitational constant) to m/s²

    ############ transform GT Ros and Pos ############
    # use rotation matrix instead of quaternion
    gt_imu_rotmat = art.math.quaternion_to_rotation_matrix(gt_rot.reshape(-1, 4)) # num*24, 3,3
    
    ### Coordinate Transform: from optitrack to xsens ###
    gt_imu_rotmat = torch.tensor([[[0, 1, 0], [0, 0, 1], [1, 0, 0.]]]) @ gt_imu_rotmat # Transform the world coordinates
    gt_imu_rotmat = gt_imu_rotmat @ torch.tensor([[[0, 0, 1], [1, 0, 0], [0, 1, 0.]]]) # Transform the object coordinates: Multiply from the right
    gt_imu_rotmat = gt_imu_rotmat.view(-1, 12, 3, 3)
    ### Coordinate Transform: optitrack to xsens ###
    gt_pos = gt_pos[:, :, [1,2,0]] 

    ################################################
    ########## only for debug purpose ###############
    # p2 = art.math.axis_angle_to_rotation_matrix(pose2).view(-1, 24, 3, 3)
    # grot2, joint2, vert2 = body_model.forward_kinematics(p2, None, tran2, calc_mesh=True)

    # verts12 = torch.cat((vert[:, vi_mask], vert2[:, vi_mask]), dim=1)
    # acc = _syn_acc(verts12)
    ##############################

    # Define the chunk size (desired number of frames in each smaller chunk)
    chunk_size = pose1.shape[0]//600  # You can set this to whatever smaller N you need
    # Use torch.chunk to divide each tensor along the first dimension (N) by chunk_size
    out_pose1_chunks = list(torch.chunk(pose1, chunk_size, dim=0))
    out_tran1_chunks = list(torch.chunk(tran1, chunk_size, dim=0))
    out_pose2_chunks = list(torch.chunk(pose2, chunk_size, dim=0))
    out_tran2_chunks = list(torch.chunk(tran2, chunk_size, dim=0))

    out_vacc_chunks = list(torch.chunk(acc, chunk_size, dim=0))
    out_vrot_chunks = list(torch.chunk(imu_rotmat, chunk_size, dim=0))
    out_uwb_chunks = list(torch.chunk(uwb, chunk_size, dim=0))
    out_offset_chunks = list(torch.chunk(offset, chunk_size, dim=0))

    out_vrot1_chunks = list(torch.chunk(imu_rotmat[:,:6], chunk_size, dim=0))
    out_vrot2_chunks = list(torch.chunk(imu_rotmat[:,-6:], chunk_size, dim=0))
    out_vacc1_chunks = list(torch.chunk(acc[:, :6], chunk_size, dim=0))
    out_vacc2_chunks = list(torch.chunk(acc[:, -6:], chunk_size, dim=0))
    out_uwb1_chunks = list(torch.chunk(uwb[:, :6, :6], chunk_size, dim=0))
    out_uwb2_chunks = list(torch.chunk(uwb[:, -6:, -6:], chunk_size, dim=0))
    out_joint1_chunks = list(torch.chunk(joint1[:, :24].contiguous(), chunk_size, dim=0))
    out_joint2_chunks = list(torch.chunk(joint2[:, :24].contiguous(), chunk_size, dim=0))

    out_pose1.extend(out_pose1_chunks)  # N, 24, 3
    out_tran1.extend(out_tran1_chunks)  # N, 3
    out_pose2.extend(out_pose2_chunks)  # N, 24, 3
    out_tran2.extend(out_tran2_chunks)  # N, 3

    out_vacc.extend(out_vacc_chunks)  # N, 12, 3  IMU is on l/r wrist
    out_vrot.extend(out_vrot_chunks)  # N, 12, 3, 3 IMU measures the orientation of l/r elbow
    out_uwb.extend(out_uwb_chunks)
    out_offset.extend(out_offset_chunks)

    out_vrot1.extend(out_vrot1_chunks)
    out_vrot2.extend(out_vrot2_chunks)
    out_vacc1.extend(out_vacc1_chunks)
    out_vacc2.extend(out_vacc2_chunks)
    out_uwb1.extend(out_uwb1_chunks)
    out_uwb2.extend(out_uwb2_chunks)
    out_joint1.extend(out_joint1_chunks)
    out_joint2.extend(out_joint2_chunks)

    # breakpoint()

    # out_pose1.append(pose1.clone())  # N, 24, 3
    # out_tran1.append(tran1.clone())  # N, 3
    # out_pose2.append(pose2.clone())  # N, 24, 3
    # out_tran2.append(tran2.clone())  # N, 3

    # out_vacc.append(acc.clone())  # N, 12, 3  IMU is on l/r wrist
    # out_vrot.append(imu_rotmat.clone())  # N, 12, 3, 3 IMU measures the orientation of l/r elbow
    # out_uwb.append(uwb.clone())
    # out_offset.append(offset.clone())

    # out_vrot1.append(imu_rotmat[:,:6].clone())
    # out_vrot2.append(imu_rotmat[:,-6:].clone())
    # out_vacc1.append(acc[:, :6].clone())
    # out_vacc2.append(acc[:, -6:].clone())
    # out_uwb1.append(uwb[:, :6, :6].clone())
    # out_uwb2.append(uwb[:, -6:, -6:].clone())
    # out_joint1.append(joint1[:, :24].contiguous().clone())
    # out_joint2.append(joint2[:, :24].contiguous().clone())

    # breakpoint()#########
    # sync_acc1 = _syn_acc(vert[:, vi_mask])
    # sync_acc2 = _syn_acc(gt_pos[:,:6])
    # acc1 = acc[:, :6]
    # breakpoint()######

    sum_time += pose1.shape[0]
    
print("total time     : ", sum_time/3600)

# torch.save({'pose1': out_pose1, 
#             'tran1': out_tran1, 
#             'pose2': out_pose2, 
#             'tran2': out_tran2, 
#             'ori': out_vrot, 
#             'acc': out_vacc, 
#             "vuwb": out_uwb,
#             "offset": out_offset}, os.path.join('data/processed', "test.pt"))

if True: # if saving test set

    os.makedirs("data/test_600/person1", exist_ok=True)
    os.makedirs("data/test_600/person2", exist_ok=True)
    torch.save({'acc': out_vacc1, 'ori': out_vrot1, 'pose': out_pose1, 'tran': out_tran1, "vuwb":out_uwb1,"offset":out_offset[0]}, os.path.join("data/test_600/person1", "test.pt"))
    torch.save({'acc': out_vacc2, 'ori': out_vrot2, 'pose': out_pose2, 'tran': out_tran2, "vuwb":out_uwb2,"offset":out_offset[0]}, os.path.join("data/test_600/person2", "test.pt"))
    torch.save(out_uwb, os.path.join(os.path.join("data/test_600"), 'vuwb_2human12.pt'))
if False: # if saving train set
    save_dir1 = "data/train/person1"
    save_dir2 = "data/train/person2"
    os.makedirs(save_dir1, exist_ok=True)
    os.makedirs(save_dir2, exist_ok=True)

    torch.save(out_pose1, os.path.join(save_dir1, 'pose.pt'))
    torch.save(out_tran1, os.path.join(save_dir1, 'tran.pt'))
    torch.save(out_joint1, os.path.join(save_dir1, 'joint.pt'))
    torch.save(out_vrot1, os.path.join(save_dir1, 'vrot.pt'))
    torch.save(out_vacc1, os.path.join(save_dir1, 'vacc.pt'))
    torch.save(out_uwb1, os.path.join(save_dir1, 'vuwb.pt'))
    torch.save(out_offset, os.path.join(save_dir1, 'offset.pt'))

    torch.save(out_pose2, os.path.join(save_dir2, 'pose.pt'))
    torch.save(out_tran2, os.path.join(save_dir2, 'tran.pt'))
    torch.save(out_joint2, os.path.join(save_dir2, 'joint.pt'))
    torch.save(out_vrot2, os.path.join(save_dir2, 'vrot.pt'))
    torch.save(out_vacc2, os.path.join(save_dir2, 'vacc.pt'))
    torch.save(out_uwb2, os.path.join(save_dir2, 'vuwb.pt'))
    torch.save(out_offset, os.path.join(save_dir2, 'offset.pt'))

    torch.save(out_uwb, os.path.join(os.path.join("data/train/" 'vuwb_2human12.pt')))
    

#  seems good: 2024_10_16-11_45_44_0.npz (long but good) 10-23-16-44
#  2024_10_14-11_27_10_1 28220 mean 0.8
#  the rotation of the second person head is not good.

#  seems  drift a lot: 2024_10_16-12_00_57_1.npz 2024_10_14-11_49_11_1.npz  [2024_10_16-11_29_34_1.npz] [2024_10_23-16_44_54_2] 2024_10_23-17_00_41_1.npz