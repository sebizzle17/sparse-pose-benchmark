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
from config import paths
import glob
import pandas as pd


def main(split, seq_list):
    out_pose, out_tran, out_rot, out_acc, out_uwb = [], [], [], [], []
    out_beta, out_gender = [], []
    out_acc_gtrotated, out_rot_gt, out_opt_acc = [], [], []

    batch_size = 10_000
    batch_index_log = []

    # gt_rot, gt_acc, gt_uwb, gt_opt_pos = [], [], [], []

    # Find all npz files grouped by sequence folder, keep only the latest (sorted by filename)
    all_npz = glob.glob(os.path.join(paths.results_dir, '*/*.npz'))

    latest_npz_per_seq = {}
    for p in all_npz:
        seq_name = os.path.basename(os.path.dirname(p))
        if seq_name not in seq_list:
            continue

        # Only accept NPZs that start with the sequence name (folder may contain other npz files)
        base = os.path.basename(p)
        if not base.startswith(seq_name):
            continue

        latest_npz_per_seq.setdefault(seq_name, []).append(p)

    # For each sequence, keep only the last NPZ (sorted by filename / timestamp)
    file_paths = []
    for seq_name, paths_list in latest_npz_per_seq.items():
        paths_list = sorted(paths_list)
        file_paths.append(paths_list[-1])

    print(f"Found {len(file_paths)} NPZ files (latest per sequence) for {split} set.")

    shape_csv = os.path.join(paths.exec_dir, 'shape.csv')

    # --- Load shape CSV and build lookup from sequence name to gender ---
    shape_df = pd.read_csv(shape_csv)
    seq_to_gender = dict(zip(shape_df["name"], shape_df["gender"]))

    for npz_fname in sorted(file_paths):
        seq_name = os.path.basename(os.path.dirname(npz_fname))
        if seq_name not in seq_list:
            print(f"Skip {seq_name}, not in {split} set")
            continue
        
        print(f"Adding {seq_name} to {split} set")

        cdata = np.load(npz_fname)
        pose = torch.tensor(np.asarray(cdata['pose'], np.float32)).view(-1, 24,3) # N,24,3
        tran = torch.tensor(np.asarray(cdata['tran'], np.float32))                # N,3
        beta = torch.tensor(np.asarray(cdata['beta'], np.float32)).view(-1, 10)

        rot = torch.tensor(np.asarray(cdata['rot'] , np.float32))                   # N,12,3,3
        acc = torch.tensor(np.asarray(cdata['acc'] , np.float32))                   # N,12,3
        uwb = torch.tensor(np.asarray(cdata['uwb'], np.float32))                    # N,12,12

        acc_gtrotated = torch.tensor(np.asarray(cdata['acc_gtrotated'] , np.float32))        # N,12,3
        opt_acc = torch.tensor(np.asarray(cdata['opt_acc'] , np.float32))        # N,12,3
        rot_gt = torch.tensor(np.asarray(cdata['opt_rot'], np.float32))

        if seq_name not in seq_to_gender:
            raise KeyError(f"Sequence {seq_name} not found in shape.csv person1 column")
        gender = seq_to_gender[seq_name]

        num_frames = pose.shape[0]
        num_batches = int(np.ceil(num_frames / batch_size))

        for b in range(num_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, num_frames)

            out_pose.append(pose[start:end])
            out_tran.append(tran[start:end])
            out_beta.append(beta)
            out_rot.append(rot[start:end])
            out_acc.append(acc[start:end])
            out_uwb.append(uwb[start:end])
            out_gender.append(gender)

            out_acc_gtrotated.append(acc_gtrotated[start:end])
            out_rot_gt.append(rot_gt[start:end])
            out_opt_acc.append(opt_acc[start:end])

            batch_index_log.append({
                "sequence": seq_name,
                "batch": b,
                "start_idx": start,
                "end_idx": end
            })

        ############


    save_folder = os.path.join(paths.export_dir)
    os.makedirs(save_folder, exist_ok=True)

    if split == 'train':
        torch.save({
                    'acc': out_acc, 
                    'ori': out_rot, 
                    'betas': out_beta,
                    "gender": out_gender,
                    "vuwb":out_uwb,
                    "offset": None,

                    'pose': out_pose, 
                    'tran': out_tran, 

                    'acc_gtrotated_sensor': out_acc_gtrotated, 
                    'ori_gt': out_rot_gt, 
                    # 'gt_uwb': gt_uwb,
                    # 'gt_uwb_all': gt_uwb_all,

                    # 'gt_vert': gt_opt_pos,

                    # 'gt_ori': gt_rot,
                    # 'gt_acc': gt_acc,

        }, os.path.join(save_folder, f"train.pt"))

    if split == 'test':
        torch.save({
            # Evaluation file
            'acc': out_acc, 
            'ori': out_rot, 
            'betas': out_beta,
            "gender": out_gender,
            "vuwb":out_uwb,
            "offset": None,
            'pose': out_pose, 
            'tran': out_tran, 

            'acc_gtrotated_sensor': out_acc_gtrotated, 
            'ori_gt': out_rot_gt, 

        }, os.path.join(save_folder, f"hidden_{split}_gt.pt"))
    
    if split == 'test':
        torch.save({
            'acc': out_acc, 
            'ori': out_rot, 
            'betas': out_beta,
            "gender": out_gender,
            "vuwb":out_uwb,
            "offset": None,

            # 'acc_gtrotated_sensor': out_acc_gtrotated, 
            # 'ori_gt': out_rot_gt, 
        }, os.path.join(save_folder, f"test.pt"))
    
    
    # Latex table format printout of batch indices
    print(f"{split} set:")
    for i, entry in enumerate(batch_index_log):
        print(
            f"{i} & "
            f"{entry['sequence']} & "
            f"{entry['batch']} & "
            f"{entry['start_idx']}--{entry['end_idx']-1} \\\\"
        )
    

if __name__ == "__main__":
    train_set = ["HE01", "HE02", "HE03", "HH01", "HH02", "HH03", "HG01", "HG02", "HB02", "HB03", "HA01", "HC03"]
    test_set = ["HI01", "HD01", "HF01", "HI02", "HD02", "HF02", "HI03", "HD03", "HJ03"]

    main('train', seq_list=train_set)
    main('test', seq_list=test_set)