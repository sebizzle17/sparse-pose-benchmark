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

from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.renderables.rigid_bodies import RigidBodies
from aitviewer.renderables.spheres import Spheres
from aitviewer.viewer import Viewer
from config import settings, paths
C.update_conf({"window_type": "pyglet"})
smpl_layer = SMPLLayer(model_type="smpl", gender='neutral', device=C.device)


body_model = art.ParametricModel(paths.smpl_pkl_file)
vi_mask = torch.tensor([1961, 5424, 1176, 4662, 457, 3021]) # lr wrist, lr knee, head, root
ji_mask = torch.tensor([18, 19, 4, 5, 15, 0])   # lr elbow, lr knee, head, root

index_name = ['lhand-1', 'rhand-1', 'lknee-1', 'rknee-1', 'head-1','root-1', 'lhand-2', 'rhand-2', 'lknee-2', 'rknee-2', 'head-2','root-2']
colors = [ "blue", "orange", "green", "red", "purple", "brown", "pink", "gray", "olive", "cyan", "magenta", "yellow"]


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

def vis_uwb(uwb, syn_dismat):
    ############################ qualify the distance matrix############################


    # Plotting the data
    plt.figure(figsize=(20, 10))

    plt.plot(list(syn_dismat[:, 5,4]) , label="sync root-head", color="blue", linewidth=2)
    plt.plot(list(uwb[:, 5,4]), label="sensor root-head", color="red", linestyle="--", linewidth=2)

    plt.plot(list(syn_dismat[:, 0,1]) , label="sync L-R hands", color="blue", linewidth=1)
    plt.plot(list(uwb[:, 0,1]), label="sensor L-R hands", color="red", linestyle="--", linewidth=1)

    plt.plot(list(syn_dismat[:, 0,5]) , label="sync lhand-root", color=colors[5], linewidth=0.5)
    plt.plot(list(uwb[:, 0,5]), label="sensor lhand-root", color=colors[4], linestyle="--", linewidth=0.5)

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
    for i in range(6):
        plt.plot( list(angles[:,i]) , label=f"rot angle between {index_name[i]}", color=colors[i], linewidth=1)


    # Adding titles and labels
    plt.title("Angles between Synthetic vs Sensor Readings")
    plt.xlabel("Time Sequence")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()

def vis_acc(sync_acc, acc):
    ############################ qualify the acceleration ############################


    # Plotting the data
    plt.figure(figsize=(50, 70))

    plt.plot(np.array(sync_acc[:, 5, 0]) , label="sync root acc", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 5, 0]), label="sensor root acc", color="red", linestyle="--", linewidth=1)

    plt.plot(np.array(sync_acc[:, 5, 1]+10) , label="sync root acc", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 5, 1]+10), label="sensor root acc", color="red", linestyle="--", linewidth=1)

    plt.plot(np.array(sync_acc[:, 5, 2]+20) , label="sync root acc", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 5, 2]+20), label="sensor root acc", color="red", linestyle="--", linewidth=1)

    plt.plot(np.array(sync_acc[:, 0, 0] +30) , label="sync lhand acc", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 0, 0]+30), label="sensor lhand acc", color="red", linestyle="--", linewidth=1)

    plt.plot(np.array(sync_acc[:, 0, 1]+40) , label="sync lhand acc", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 0, 1]+40), label="sensor lhand acc", color="red", linestyle="--", linewidth=1)

    plt.plot(np.array(sync_acc[:, 0, 2]+50) , label="sync lhand acc", color="blue", linewidth=1)
    plt.plot(np.array(acc[:, 0, 2]+50), label="sensor lhand acc", color="red", linestyle="--", linewidth=1)
    
    # Adding titles and labels
    plt.title(f"Comparison of Synthetic vs Sensor Readings")
    plt.xlabel("Time Sequence")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()

cdata = torch.load("/Users/sebas/git/t-bt-2025-benchmarkingSparseInertialPoseEstimation-SebastianHubold/data/UIP_DB/test.pt")
poses = cdata['pose']                # N,72
trans = cdata['tran']                # N,3
rots = cdata['ori']                    # N,12,3,3
accs = cdata['acc']                    # N,12,3
uwbs = cdata['vuwb'] 

uwb_rmse = []
acc_rmse = []
rot_rmse = []
uwb_mae = []
acc_mae = []
rot_mae = []

sequences = range(len(poses))
all_rot_angles = []
for i in sequences:
    # breakpoint()
    pose1 = poses[i].numpy()
    tran1 = trans[i].numpy()
    rot = rots[i].numpy()
    uwb = uwbs[i].numpy()
    acc = accs[i].numpy()
    
    pose_1 = torch.tensor(np.asarray(pose1, np.float32)).view(-1, 24,3)
    p = art.math.axis_angle_to_rotation_matrix(pose_1).view(-1, 24, 3, 3)
    syn_grot1, syn_joint1, syn_vert1 = body_model.forward_kinematics(p, None, torch.tensor(np.asarray(tran1, np.float32)) , calc_mesh=True)

    syn_dismat = torch.cdist(syn_vert1[:, vi_mask], syn_vert1[:, vi_mask]).numpy() # N, 12, 12
    sync_acc = _syn_acc(syn_vert1[:, vi_mask]).numpy()
    angles = art.math.angular.angle_between(
        syn_grot1[:, ji_mask].view(-1, 3, 3),
        torch.tensor(rot.reshape(-1, 3, 3))
    )
    angles = (angles * 180.0 / np.pi).reshape(-1, 6).numpy()  # degrees
    # vis_rot(angles)
    # vis_uwb(uwb, syn_dismat)
    # vis_acc(sync_acc, acc)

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
    all_rot_angles.append(angles.reshape(-1))

all_rot_angles = np.concatenate(all_rot_angles, axis=0)

mean_rot = np.mean(all_rot_angles)
std_rot = np.std(all_rot_angles)

print("========== Rotation Angle Error (degrees) ==========")
print(f"Mean : {mean_rot:.2f} deg")
print(f"Std  : {std_rot:.2f} deg")
print("===================================================")

breakpoint()

out_data = {"uwb_rmse": uwb_rmse, "acc_rmse": acc_rmse, "rot_rmse":rot_rmse}
np.savez("uip_rmse", **out_data)
out_data = {"uwb_mae": uwb_mae, "acc_mae": acc_mae, "rot_mae":rot_mae}
np.savez("uip_mae", **out_data)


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