
import articulate as art
import torch
import os
import numpy as np
from tqdm import tqdm
import glob

from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.renderables.rigid_bodies import RigidBodies
from aitviewer.renderables.spheres import Spheres
from aitviewer.viewer import Viewer
import scipy.spatial.transform as sct

C.update_conf({"smplx_models": "body_model"})
smpl_layer = SMPLLayer(model_type="smpl", gender='neutral', device=C.device)
v = Viewer()


    
vi_mask = torch.tensor([1961, 5424, 1176, 4662, 411, 3021]) # lr wrist, lr knee, head, root
ji_mask = torch.tensor([18, 19, 4, 5, 15, 0])   # lr elbow, lr knee, head, root

our_mask = torch.tensor([3021, 1961, 5424, 411, 1176, 4662]) # root, lr wrist, head, lr knee
uwb_m_mapping= torch.tensor([[1,2],[1,4],[1,5],[1,3],[1,0]
                                 ,[2,4],[2,5],[2,3],[2,0]
                                       ,[4,5],[4,3],[4,0]
                                             ,[5,3],[5,0]
                                                   ,[3,0]])
uwb_f_mapping = torch.tensor([5,7,8,6,0,10,11,9,1,14,12,3,13,4,2])
uwb_imu_mapping = torch.tensor([1, 2, 4, 5, 3, 0])
#ji_mask = torch.tensor([20, 21, 4, 5, 15, 0])
body_model = art.ParametricModel('data/basicmodel_m_lbs_10_207_0_v1.0.0.pkl')
  
def _compute_imu_local_offset(j_pos_glb,v_pos_glb,j_ori_glb):
    """
    Compute local offset between imu_placement and the corresponding joint position
    
    """
    r_glb = (j_pos_glb[:, ji_mask] - v_pos_glb[:,vi_mask])
    j_ori_glb = j_ori_glb[:, ji_mask]
    r_local_mean = torch.einsum('bij,bijk->bik', r_glb, j_ori_glb).mean(dim=0)
    return r_local_mean # 6,3
    

def _syn_uwb(p):
    """_summary_
    Synthesize UWB value from joint positions
    """
    return torch.cdist(p,p).view(-1,6,6)

def _syn_uwb2(p):
    """_summary_
    Synthesize UWB value from joint positions
    """
    return torch.cdist(p,p)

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

def _process_imu_ori(imu_rot,init_imu_ori=None,align_init_ori=False):
    if init_imu_ori is None:
        init_imu_ori = imu_rot[[0],...]
    
    init_root_ori = np.eye(3)
    if align_init_ori:
        #align all ori at time 0 to be identity, assume identical ori for all imu (syn)
        init_imu_target = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    else:
        #only assume root orientation to be identity, asuume root ori is identity, other imu is not identical to root(real)
        init_imu_target = init_root_ori @ init_imu_ori[:,0].reshape(1,1,3,3).transpose(0,1,3,2) @ init_imu_ori
    
    #offset at time 0
    cal_mat_offset = init_imu_target @ init_imu_ori.transpose(0,1,3,2)
    #Rotation from time 0 to time t
    rot_0_t = imu_rot @ init_imu_ori.transpose(0,1,3,2)
    #offset at time t
    cal_mat_offset = rot_0_t @ cal_mat_offset @ rot_0_t.transpose(0,1,3,2) 
    
    imu_rot = cal_mat_offset @ imu_rot 
    
    return imu_rot

def process_amass():
    amass_dir = 'data/processed_data/AMASS_syn'
    data_pose, data_trans, data_beta, length = [], [], [], []
    
    for npz_fname in tqdm(glob.glob(os.path.join('data_old/AMASS_raw', 'DanceDB', '*/*_poses.npz'))):
        try: cdata = np.load(npz_fname)
        except: continue

        framerate = int(cdata['mocap_framerate'])
        if framerate == 120: step = 2
        elif framerate == 60 or framerate == 59: step = 1
        else: continue

        data_pose.extend(cdata['poses'][::step].astype(np.float32))
        data_trans.extend(cdata['trans'][::step].astype(np.float32))
        data_beta.append(cdata['betas'][:10])
        length.append(cdata['poses'][::step].shape[0])

    assert len(data_pose) != 0, 'AMASS dataset not found. Check config.py or comment the function process_amass()'
    length = torch.tensor(length, dtype=torch.int)
    shape = torch.tensor(np.asarray(data_beta, np.float32))
    tran = torch.tensor(np.asarray(data_trans, np.float32))
    pose = torch.tensor(np.asarray(data_pose, np.float32)).view(-1, 52, 3)
    pose[:, 23] = pose[:, 37]     # right hand
    pose = pose[:, :24].clone()   # only use body

    # align AMASS global fame with DIP
    amass_rot = torch.tensor([[[1, 0, 0], [0, 0, 1], [0, -1, 0.]]])
    tran = amass_rot.matmul(tran.unsqueeze(-1)).view_as(tran) #x,y,z -> x,z,-y
    pose[:, 0] = art.math.rotation_matrix_to_axis_angle(
        amass_rot.matmul(art.math.axis_angle_to_rotation_matrix(pose[:, 0])))
    

    print('Synthesizing IMU accelerations and orientations')
    b = 0
    out_pose, out_shape, out_tran, out_joint, out_vrot, out_vacc = [], [], [], [], [], []
    out_offset = []
    out_uwb = []
    for i, l in tqdm(list(enumerate(length))):
        if l <= 12: b += l; print('\tdiscard one sequence with length', l); continue

        p = art.math.axis_angle_to_rotation_matrix(pose[b:b + l]).view(-1, 24, 3, 3)
        grot, joint, vert = body_model.forward_kinematics(p, shape[i], tran[b:b + l], calc_mesh=True)

        pose_amass = pose[b:b + l].reshape(-1, 72).numpy()
        tran_amass = tran[b:b + l].numpy()
        grot_amass = grot[:, ji_mask].numpy()

        smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=pose_amass[:, 3:],  poses_root=pose_amass[:, :3], trans=tran_amass, color=(0.1,0.1,0.1,0.8))
        verts_ = Spheres(vert.numpy(), color=(1.0, 0.0, 0.0, 0.5), position=np.array([0, 0.0, 0.0]))
        jts_ = Spheres(joint.numpy(), color=(0.0, 0.0, 1.0, 1), position=np.array([0, 0.0, 0.0]))
        v.scene.add(smpl_seq, verts_, jts_)

        rbs = RigidBodies(vert[:, vi_mask].numpy(), grot_amass)
        v.scene.add(rbs)
        ################################################################
        # Our data:
        data = np.load('data/processed/2024_10_03-18_57_35.npz')
        
        # too long data !!! take 8000 only
        pose_ = data['pose1'][:8000]
        tran_ = data['tran1'][:8000]
        pose_uwb = torch.tensor(np.asarray(pose_, np.float32))
        tran_uwb = torch.tensor(np.asarray(tran_, np.float32))
        
        # synthetic rigid bodies
        pose_rotmat = art.math.axis_angle_to_rotation_matrix(pose_uwb.view(-1, 24, 3)).view(-1, 24, 3, 3)
        grot2, joint2, vert2 = body_model.forward_kinematics(pose_rotmat, None, tran_uwb, calc_mesh=True)

        smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=pose_[:, 3:],  poses_root=pose_[:, :3], trans=tran_, color=(0.3, 0.3, 0.3,0.8))
        verts_ = Spheres(vert2.numpy(), color=(1.0, 0.0, 0.0, 0.5), position=np.array([0, 0.0, 0.0]))
        jts_ = Spheres(joint2.numpy(), color=(0.0, 0.0, 1.0, 1), position=np.array([0, 0.0, 0.0]))
        v.scene.add(smpl_seq, verts_, jts_)
        
        rbs = RigidBodies(vert2[:, vi_mask].numpy(), grot2[:, ji_mask].numpy(), name='synthetic')
        v.scene.add(rbs)

        # Real OptiTrack readings!!!
        rot_opt = data['gt_rot'].reshape(-1, 12, 4)[:8000, : 6] # first 8000 frames, quaternion (w,x,y,z)
        rot_opt = torch.tensor(np.asarray(rot_opt, np.float32))
        opt_rotmat = art.math.quaternion_to_rotation_matrix(rot_opt.reshape(-1, 4))
        
        ### Coordinate Transform: from optitrack to xsens ###
        opt_rotmat = torch.tensor([[[0, 1, 0], [0, 0, 1], [1, 0, 0.]]]) @ opt_rotmat # Transform the world coordinates
        opt_rotmat = opt_rotmat @ torch.tensor([[[0, 0, 1], [1, 0, 0], [0, 1, 0.]]]) # Transform the object coordinates: Multiply from the right

        rbs = RigidBodies(vert2[:, vi_mask].numpy(), opt_rotmat.reshape(-1, 6, 3, 3).numpy(), name='Optitrack readings transformed')
        v.scene.add(rbs)

        # Real IMU readings!!!
        rot_imu = data['rot'].reshape(-1, 12, 4)[:8000, :6] # first 8000 frames, quaternion (w,x,y,z)
        rot_imu = torch.tensor(np.asarray(rot_imu, np.float32))
        imu_mat = art.math.quaternion_to_rotation_matrix(rot_imu.reshape(-1, 4))
        
        ### Coordinate Transform: from optitrack to xsens ###
        imu_mat = torch.tensor([[[0, 1, 0], [0, 0, 1], [1, 0, 0.]]]) @ imu_mat # Transform the world coordinates
        imu_mat = imu_mat @ torch.tensor([[[0, 0, 1], [1, 0, 0], [0, 1, 0.]]]) # Transform the object coordinates: Multiply from the right

        # ([3021, 1961, 5424, 411, 1176, 4662]) # root, lr wrist, head, lr knee
        rbs = RigidBodies(vert2[:, vi_mask].numpy(), imu_mat.reshape(-1, 6, 3, 3).numpy(), name='IMU readings transformed')
        v.scene.add(rbs)

        v.playback_fps = 60.0
        v.run_animations = True
        v.run()
        breakpoint()

        out_pose.append(pose[b:b + l].clone())  # N, 24, 3
        out_tran.append(tran[b:b + l].clone())  # N, 3
        out_shape.append(shape[i].clone())  # 10
        out_joint.append(joint[:, :24].contiguous().clone())  # N, 24, 3
        out_vacc.append(_syn_acc(vert[:, vi_mask]))  # N, 6, 3  IMU is on l/r wrist
        #out_vacc.append(_syn_acc(joint[:, ji_mask]))
        out_vrot.append(grot[:, ji_mask])  # N, 6, 3, 3 IMU measures the orientation of l/r elbow

            #out_uwb.append(_syn_uwb(joint[:, ji_mask]))
        out_uwb.append(_syn_uwb(vert[:, vi_mask]))
        offset = _compute_imu_local_offset(joint, vert, grot)
        out_offset.append(offset)
        b += l

    print('Saving')
    os.makedirs(amass_dir, exist_ok=True)
    test_folder = os.path.join(amass_dir,f"test_split")
    os.makedirs(test_folder, exist_ok=True)
    torch.save(out_pose, os.path.join(test_folder, 'pose.pt'))
    torch.save(out_shape, os.path.join(test_folder, 'shape.pt'))
    torch.save(out_tran, os.path.join(test_folder, 'tran.pt'))
    torch.save(out_joint, os.path.join(test_folder, 'joint.pt'))
    torch.save(out_vrot, os.path.join(test_folder, 'vrot.pt'))
    torch.save(out_vacc, os.path.join(test_folder, 'vacc.pt'))
    torch.save(out_uwb, os.path.join(test_folder, 'vuwb.pt'))
    torch.save(out_offset, os.path.join(test_folder, 'offset.pt'))
    torch.save({'acc': out_vacc, 'ori': out_vrot, 'pose': out_pose, 'tran': out_tran, "vuwb":out_uwb,"offset":offset}, os.path.join(test_folder, "test.pt"))
    print('Synthetic AMASS dataset is saved at', amass_dir)
    #print('Synthetic AMASS dataset is saved at', os.path.join(amass_dir,f"no_tc"))


if __name__ == '__main__':
    process_amass()
    
    