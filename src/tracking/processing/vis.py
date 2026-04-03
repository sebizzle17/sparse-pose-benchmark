import articulate as art
import torch
import os
import numpy as np
from tqdm import tqdm
import glob
import argparse

from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer
import scipy.spatial.transform as sct
from config import settings

smpl_layer = SMPLLayer(model_type="smpl", gender=settings.gender, device=C.device)
v = Viewer()

parser = argparse.ArgumentParser()
parser.add_argument(
    "--seq",
    type=int,
    nargs="+",
    required=True,
    help="One or more sequence indices to visualize (applies to both input and output). Write the numbers seperated by space, e.g. --seq 23 24 25"
)
parser.add_argument("--input", type=str, default=None, help="Path to input .pt file")
parser.add_argument(
    "--secondinput",
    type=str,
    default=None,
    help="Path to second input .pt file (visualized together with --input using same seq indices)"
)
parser.add_argument("--output", type=str, default=None, help="Path to output .pt file")
parser.add_argument(
    "--origin",
    action="store_true",
    help="If set, reset translation to origin in x and z (keep y unchanged)"
)
parser.add_argument(
    "--no-trans",
    action="store_true",
    help="If set, do not apply translation (only pose)"
)
args = parser.parse_args()

def add_sequence(pose, tran, color, reset_origin=False, no_trans=False):
    """
    pose:
      (T, 24, 3) axis-angle
      (T, 72)
      (T, 24, 3, 3) rotation matrices
    tran:
      (T, 3)
    """

    # --- Handle rotation matrices ---
    if pose.ndim == 4 and pose.shape[1:4] == (24, 3, 3):
        T = pose.shape[0]
        pose = sct.Rotation.from_matrix(
            pose.reshape(-1, 3, 3)
        ).as_rotvec().reshape(T, 24, 3)

    # --- Handle flattened axis-angle ---
    if pose.ndim == 2:
        pose = pose.reshape(pose.shape[0], 24, 3)

    if pose.ndim != 3 or pose.shape[1:] != (24, 3):
        raise ValueError(f"Unsupported pose shape: {pose.shape}")

    # --- Optionally align translation to origin only in x and z (keep y absolute) ---
    if reset_origin and tran is not None:
        tran = tran.clone()
        tran[:, 0] -= tran[0, 0]  # x
        tran[:, 2] -= tran[0, 2]  # z
    
    if no_trans:
        tran = None

    # --- Split root / body ---
    poses_root = pose[:, 0, :]                 # (T, 3)
    poses_body = pose[:, 1:, :].reshape(pose.shape[0], -1)  # (T, 69)

    smpl_seq = SMPLSequence(
        smpl_layer=smpl_layer,
        poses_body=poses_body,
        poses_root=poses_root,
        trans=tran,
        color=color
    )

    v.scene.add(smpl_seq)

if args.input is None and args.secondinput is None and args.output is None:
    raise ValueError("At least one of --input, --secondinput, or --output must be provided")

if args.input is not None:
    input_data = torch.load(args.input, map_location="cpu")
    # input format: keys 'pose', 'tran', each containing multiple sequences
    poses = input_data["pose"]
    trans = input_data["tran"]

    for seq_idx in args.seq:
        add_sequence(
            poses[seq_idx],
            trans[seq_idx],
            color=(0.3, 0.3, 0.3, 1),
            reset_origin=args.origin,
            no_trans=args.no_trans
        )

if args.secondinput is not None:
    second_input_data = torch.load(args.secondinput, map_location="cpu")
    poses2 = second_input_data["pose"]
    trans2 = second_input_data["tran"]

    for seq_idx in args.seq:
        add_sequence(
            poses2[seq_idx],
            trans2[seq_idx],
            color=(0.3, 0.6, 0.9, 1),
            reset_origin=args.origin,
            no_trans=args.no_trans
        )

if args.output is not None:
    output_data = torch.load(args.output, map_location="cpu")
    # output format: dict-like: 0:{pose,tran}, 1:{pose,tran}, ...
    keys = sorted(output_data.keys())

    for seq_idx in args.seq:
        k = keys[seq_idx]
        seq = output_data[k]
        try:
            add_sequence(
                seq["pose"],
                seq["tran"],
                color=(0.8, 0.3, 0.3, 1),
                reset_origin=args.origin,
                no_trans=args.no_trans
            )
        except Exception as e:
            print(f"Failed to add output sequence {seq_idx}, maybe you switched --input and --output?: {e}")
            exit(1)

v.playback_fps = 60.0
v.run_animations = True
v.run()
