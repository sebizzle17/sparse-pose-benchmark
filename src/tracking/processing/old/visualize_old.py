'''
save to smaller chunks
check the quality of data
filter out bad ones
qualitative and quantitative

'''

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
smpl_layer = SMPLLayer(model_type="smpl", gender='neutral', device=C.device)


body_model = art.ParametricModel('data/basicmodel_m_lbs_10_207_0_v1.0.0.pkl')
vi_mask = torch.tensor([1961, 5424, 1176, 4662, 457, 3021]) # lr wrist, lr knee, head, root
ji_mask = torch.tensor([18, 19, 4, 5, 15, 0])   # lr elbow, lr knee, head, root

index_name = ['lhand-1', 'rhand-1', 'lknee-1', 'rknee-1', 'head-1','root-1', 'lhand-2', 'rhand-2', 'lknee-2', 'rknee-2', 'head-2','root-2']
colors = [ "blue", "orange", "green", "red", "purple", "brown", "pink", "gray", "olive", "cyan", "magenta", "yellow"]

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

file_paths = sorted(glob.glob(os.path.join('data/processed', '2024_10_16-11_45_44_2*.npz')))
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

def vis_smpl(pose1,tran1,pose2,tran2, gt_pos, gt_rot, rot):
    ############################ visualze the SMPL + ROT ############################
    v = Viewer()
    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=pose1[:, 3:],  poses_root=pose1[:, :3], trans=tran1, color=(0.3, 0.3, 0.3,0.8))
    v.scene.add(smpl_seq)
    smpl_seq = SMPLSequence(smpl_layer=smpl_layer, poses_body=pose2[:, 3:],  poses_root=pose2[:, :3], trans=tran2, color=(0.3, 0.3, 0.5,0.8))
    v.scene.add(smpl_seq)
    rbs = RigidBodies(gt_pos, gt_rot, name='GT')
    v.scene.add(rbs)
    rbs = RigidBodies(gt_pos, rot, name='sensor')
    v.scene.add(rbs)

    
    # rbs = RigidBodies(syn_vert1[:,vi_mask].numpy(), syn_grot1[:, ji_mask].numpy(), name='synthetic')
    # v.scene.add(rbs)


    v.playback_fps = 60.0
    v.run_animations = True
    v.run()

def vis_uwb(uwb, syn_dismat):
    ############################ qualify the distance matrix############################


    # Plotting the data
    plt.figure(figsize=(20, 10))

    plt.plot(list(syn_dismat[:, 5,11]) , label="sync root-root", color="blue", linewidth=2)
    plt.plot(list(uwb[:, 5,11]), label="sensor root-root", color="red", linestyle="--", linewidth=2)

    plt.plot(list(syn_dismat[:, 6,7]) , label="sync L-R hands", color="blue", linewidth=1)
    plt.plot(list(uwb[:, 6,7]), label="sensor L-R hands", color="red", linestyle="--", linewidth=1)

    plt.plot(list(syn_dismat[:, 3, 7]) , label="sync L knee- R hand", color=colors[5], linewidth=0.5)
    plt.plot(list(uwb[:, 3, 7]), label="sensor L knee- R hand", color=colors[4], linestyle="--", linewidth=0.5)

    # Adding titles and labels
    plt.title("Comparison of Synthetic vs UWB Readings")
    plt.xlabel("Time Sequence")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()

def vis_rot(angles):
    ############################ visualze the ROT Error ############################
    
    
    # Plotting the data
    plt.figure(figsize=(20, 10))
    for i in range(12):
        if i in [4, 5, 10, 11]:
            plt.plot( list(angles[:,i]) , label=f"rot angle between {index_name[i]}", color=colors[i], linewidth=1)


    # Adding titles and labels
    plt.title("Angles between Synthetic vs Sensor Readings")
    plt.xlabel("Time Sequence")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()

def vis_acc(sync_acc, acc, gt_acc):
    ############################ qualify the acceleration ############################


    # Plotting the data
    plt.figure(figsize=(50, 70))

    plt.plot(np.array(sync_acc[:, 0, 0]) , label="sync root x", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 0, 0]), label="sensor root x", color="red", linestyle="--", linewidth=1)
    # plt.plot(np.array(gt_acc[:, 0, 0]), label="optitrack root x", color="purple", linestyle="--", linewidth=1)

    plt.plot(np.array(sync_acc[:,0, 1]+10) , label="sync root y", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 0, 1]+10), label="sensor root y", color="red", linestyle="--", linewidth=1)
    # plt.plot(np.array(gt_acc[:, 0, 1]+10), label="optitrack root y", color="purple", linestyle="--", linewidth=1)

    plt.plot(np.array(sync_acc[:, 0, 2]+20) , label="sync root z", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 0, 2]+20), label="sensor root z", color="red", linestyle="--", linewidth=1)
    # plt.plot(np.array(gt_acc[:,0, 2]+20), label="optitrack root z", color="purple", linestyle="--", linewidth=1)

    plt.plot(np.linalg.norm(np.array(sync_acc[:, 0]+40), axis=1) , label="sync root x", color="blue", linewidth=1)
    plt.plot(np.linalg.norm(np.array(acc[:, 0]+40), axis=1), label="sensor root x", color="red", linestyle="--", linewidth=1)

    
    # plt.plot(np.array(sync_acc[:, 11, 0] +30) , label="sync root acc", color="blue", linewidth=1)
    # plt.plot(np.array(acc[:, 11, 0]+30), label="sensor root acc", color="red", linestyle="--", linewidth=1)

    # plt.plot(np.array(sync_acc[:, 11, 1]+40) , label="sync root acc", color="blue", linewidth=1)
    # plt.plot(np.array(acc[:, 11, 1]+40), label="sensor root acc", color="red", linestyle="--", linewidth=1)

    # plt.plot(np.array(sync_acc[:, 11, 2]+50) , label="sync root acc", color="blue", linewidth=1)
    # plt.plot(np.array(acc[:, 11, 2]+50), label="sensor root acc", color="red", linestyle="--", linewidth=1)
    
    # Adding titles and labels
    plt.title(f"Comparison of Synthetic vs Sensor Readings of {os.path.basename(npz_fname)}")
    plt.xlabel("Time Sequence")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()

def vis_uwb_residual(uwb, syn_dismat):
    ############################ qualify the distance matrix############################


    # Plotting the data
    plt.figure(figsize=(20, 10))

    plt.plot(list(syn_dismat[:, 5,11] - uwb[:, 5,11]) , label="sync - sensor root-root", color="blue", linewidth=2)
    plt.plot(list(syn_dismat[:, 6,7]- uwb[:, 6,7]) , label=" L-R hands", color="red", linestyle="--", linewidth=1)

    plt.plot(list(syn_dismat[:, 3, 7]- uwb[:, 3, 7]) , label="sync L knee- R hand", color=colors[5], linewidth=0.5)

    # Adding titles and labels
    plt.title("Comparison of Synthetic vs UWB Readings")
    plt.xlabel("Time Sequence")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()

def vis_acc_residual(sync_acc, acc):
    ############################ qualify the acceleration ############################


    # Plotting the data
    plt.figure(figsize=(50, 70))

    plt.plot(np.array(sync_acc[:, 5, 0]- acc[:, 5, 0]) , label=" root x", color="blue", linewidth=1)

    plt.plot(np.array(sync_acc[:, 5, 1]-acc[:, 5, 1]+5) , label=" root y", color="blue", linewidth=1)

    plt.plot(np.array(sync_acc[:, 5, 2]-acc[:, 5, 2]+10) , label=" root z", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 5, 2]+20), label="sensor root acc", color="red", linestyle="--", linewidth=1)

    plt.plot(np.array(sync_acc[:, 11, 0] -acc[:, 11, 0] +20) , label=" root x", color="blue", linewidth=1)

    plt.plot(np.array(sync_acc[:, 11, 1]-acc[:, 11, 1]+25) , label=" root y", color="blue", linewidth=1)

    plt.plot(np.array(sync_acc[:, 11, 2]-acc[:, 11, 2]+30) , label=" root z", color="blue", linewidth=1)
    
    # Adding titles and labels
    plt.title(f"Comparison of Synthetic vs Sensor Readings of {os.path.basename(npz_fname)}")
    plt.xlabel("Time Sequence")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    uwb_rmse = []
    acc_rmse = []
    rot_rmse = []

    uwb_mae = []
    acc_mae = []
    rot_mae = []


    for npz_fname in tqdm(file_paths):

        # npz_fname = random.choice(file_paths)
        # npz_fname = file_paths[4]

        cdata = np.load(npz_fname)
        print(npz_fname)
        
        pose1 = cdata['pose1']                # N,72
        tran1 = cdata['tran1']                # N,3
        pose2 = cdata['pose2']
        tran2 = cdata['tran2']
        rot = cdata['rot']                    # N,12,3,3
        acc = cdata['acc']                    # N,12,3
        gt_rot = cdata['gt_rot']              # N,12,3,3
        gt_pos = cdata['gt_pos']              # N,12,3
        uwb = cdata['uwb']                    # N,12,12

        ##### move initial position to opt #####
        #### get the offset of optitrack to body surface####
        init_pos1 = gt_pos[0, 5] - 0.05 * get_forward_direction(pose1[0, :3])  # Move 0.05 meter forward
        init_pos2 = gt_pos[0, 11] - 0.05 * get_forward_direction(pose2[0, :3])  # Move 0.05 meter forward
        
        tran1 -= tran1[0] - init_pos1
        tran2 -= tran2[0] - init_pos2
        ####################################
        # tran2 -= tran2[0] - gt_pos[0, 11]

        # tran1 = gt_pos[:, 5] # sliding foot
        # tran2 = gt_pos[:,11]

        ### synthetic ###
        pose_1 = torch.tensor(np.asarray(pose1, np.float32)).view(-1, 24,3)
        p = art.math.axis_angle_to_rotation_matrix(pose_1).view(-1, 24, 3, 3)
        syn_grot1, syn_joint1, syn_vert1 = body_model.forward_kinematics(p, None, torch.tensor(np.asarray(tran1, np.float32)) , calc_mesh=True)

        pose_2 = torch.tensor(np.asarray(pose2, np.float32)).view(-1, 24,3)
        p2 = art.math.axis_angle_to_rotation_matrix(pose_2).view(-1, 24, 3, 3)
        syn_grot2, syn_joint2, syn_vert2 = body_model.forward_kinematics(p2, None, torch.tensor(np.asarray(tran2, np.float32)) , calc_mesh=True)
        #########

        # concatenate both people
        verts12 = torch.cat((syn_vert1[:, vi_mask], syn_vert2[:, vi_mask]), dim=1)
        
        syn_dismat = torch.cdist(verts12,verts12).numpy() # N, 12, 12
        sync_acc = _syn_acc(verts12).numpy()
        # sync_rot = torch.cat((syn_grot1[:, ji_mask], syn_grot2[:, ji_mask]), dim=1) # N,12,3,3
        # angles = art.math.angular.angle_between(sync_rot.view(-1, 3,3), torch.tensor(rot.reshape(-1, 3, 3)))
        # angles = angles.reshape(-1,12).numpy() # (N, 12)

        # syn_dismat = torch.cdist(torch.tensor(gt_pos),torch.tensor(gt_pos)).numpy()
        gt_acc = _syn_acc(torch.tensor(gt_pos)).numpy()
        # sync_rot =  torch.tensor(gt_rot)
        # angles = art.math.angular.angle_between(sync_rot.view(-1, 3,3), torch.tensor(rot.reshape(-1, 3, 3)))
        # angles = angles.reshape(-1,12).numpy() # (N, 12)

        # breakpoint()
        # acc -= acc[950]- sync_acc[950]

        #################

        # vis_rot(angles)
        # vis_uwb(uwb, syn_dismat)
        vis_acc(sync_acc, acc, gt_acc)
        # vis_uwb_residual(uwb, syn_dismat)
        # vis_acc_residual(sync_acc, acc)
        acc_mean = np.mean(acc - sync_acc)
        acc_std = np.std(acc - sync_acc)
        print(acc_mean, acc_std)

        uwb_mean = np.mean(uwb - syn_dismat)
        uwb_std = np.std(uwb - syn_dismat)
        # print(uwb_mean, uwb_mean)

        ########### clean the acc data ############
        '''use sliding window to find a segment where all joint has 0 acceleration'''
        found = False
        for i in range(pose1.shape[0]-100):
            j = i+100
            if sync_acc[i:j].max()< 0.6 and sync_acc[i:j].min()>-0.6:
                acc -= acc[i:j].mean(axis=0)
                print("found < 0.6: ", i)
                found = True
                break

        if not found:
            for i in range(pose1.shape[0]-100):
                j = i+100
                if sync_acc[i:j].max()<1 and sync_acc[i:j].min()>-1:
                    acc -= acc[i:j].mean(axis=0)
                    print("found < 1: ", i)
                    found = True
                    break
        
        if not found:
            for i in range(pose1.shape[0]-100):
                j = i+100
                if sync_acc[i:j].max()<2 and sync_acc[i:j].min()>-2:
                    acc -= acc[i:j].mean(axis=0)
                    print("found < 2: ", i)
                    found = True
                    break

        if not found:
            for i in range(pose1.shape[0]-100):
                j = i+100
                if sync_acc[i:j].max()<3 and sync_acc[i:j].min()>-3:
                    acc -= acc[i:j].mean(axis=0)
                    print("found < 3: ", i)
                    found = True
                    break

        # breakpoint()
        # acc -= acc[14100:14300].mean(axis=0)
        vis_acc(sync_acc, acc, gt_acc)
        acc_mean = np.mean(acc - sync_acc)
        acc_std = np.std(acc - sync_acc)
        print(acc_mean, acc_std)
        if not found:
            # breakpoint()
            print("bad")
        ########################

        
        ############################ filter the data ############################
        # uwb
        mae_uwb = np.mean(np.abs(uwb - syn_dismat)) # Mean Absolute Error
        rmse_uwb = np.sqrt(np.mean((uwb - syn_dismat) ** 2)) # Root Mean Squared Error
        uwb_mae.append(mae_uwb)
        uwb_rmse.append(rmse_uwb)
        print(f"uwb MAE  : {mae_uwb:.2f}")
        print(f"uwb RMSE : {rmse_uwb:.2f}")
        print("-----------")

        # acceleration
        mae_acc = np.mean(np.abs(acc - sync_acc))
        rmse_acc = np.sqrt(np.mean((acc - sync_acc) ** 2))
        acc_mae.append(mae_acc)
        acc_rmse.append(rmse_acc)
        print(f"Acc MAE  : {mae_acc:.2f}")
        print(f"Acc RMSE : {rmse_acc:.2f}")
        print("-----------")

        # check the rotation:
        # mae_rot = np.mean(angles)
        # rmse_rot = np.sqrt(np.mean((angles ** 2)))
        # rot_mae.append(mae_rot)
        # rot_rmse.append(rmse_rot)
        # print(f"rot angles mae : {mae_rot:.2f}")
        # print(f"rot angles rmse : {rmse_rot:.2f}")
        # print()

        # if (rmse_uwb < 0.28) & (rmse_acc < 4) & (rmse_rot < 1.6):
        #     breakpoint()
        #     vis_smpl(pose1,tran1,pose2,tran2, gt_pos, gt_rot, rot)

    # breakpoint()
    out_data = {"uwb_rmse": uwb_rmse, "acc_rmse": acc_rmse, "rot_rmse":rot_rmse}
    np.savez("gt_rmse", **out_data)
    out_data = {"uwb_mae": uwb_mae, "acc_mae": acc_mae, "rot_mae":rot_mae}
    np.savez("gt_mae", **out_data)
    # data = np.load("tmp_rmse.npz")
    # uwb_rmse = data["uwb_rmse"]
    # acc_rmse = data["acc_rmse"]
    # rot_rmse = data["rot_rmse"]

    # data = np.load("tmp_mae.npz")
    # uwb_mae = data["uwb_mae"]
    # acc_mae = data["acc_mae"]
    # rot_mae = data["rot_mae"]

    print(((np.array(uwb_rmse) < 0.28) & (np.array(acc_rmse) < 4) & (np.array(rot_rmse) < 1.6)).sum())
    print(((np.array(uwb_rmse) < 0.26) & (np.array(acc_rmse) < 3.7) & (np.array(rot_rmse) < 1.5)).sum())

    uwb_rmse_ = sorted(uwb_rmse)
    acc_rmse_ = sorted(acc_rmse)
    rot_rmse_ = sorted(rot_rmse)
    plt.figure(figsize=(20, 10))
    plt.plot(list(uwb_rmse_) , label="uwb", color="blue", linewidth=2)
    plt.plot(list(acc_rmse_), label="acc", color="red", linestyle="--", linewidth=2)
    plt.plot(list(rot_rmse_) , label="rot", color="blue", linewidth=1)
    plt.title("RMSE")
    plt.legend()
    plt.grid(True)
    plt.show()
    uwb_mae_ = sorted(uwb_mae)
    acc_mae_ = sorted(acc_mae)
    rot_mae_ = sorted(rot_mae)
    plt.figure(figsize=(20, 10))
    plt.plot(list(uwb_mae_) , label="uwb", color="blue", linewidth=2)
    plt.plot(list(acc_mae_), label="acc", color="red", linestyle="--", linewidth=2)
    plt.plot(list(rot_mae_) , label="rot", color="blue", linewidth=1)
    plt.title("MAE")
    plt.legend()
    plt.grid(True)
    plt.show()