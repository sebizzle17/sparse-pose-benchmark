# Standard Visualizer for the datasets that follow the standard format given in README.md or the paper.
# Run file with
#       xvfb-run -s "-screen 0 1280x720x24" python src/experimental/visualize_datasets/std_visualizer.py --gt-path data/processed/ground_truth_datasets/totalcapture_test_gt.pt --pred-path src/platform/backend/submissions/4/totalcapture.pt --output-dir src/experimental/visualize_datasets/videos --sequence 0

import os
import pickle as pkl
from typing import List
import torch
import numpy as np
from scipy.spatial.transform import Rotation

from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.rigid_bodies import RigidBodies
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.headless import HeadlessRenderer

# Configuration 
PROJECT_ROOT = os.path.abspath(os.getcwd())

C.update_conf({
    "smplx_models": os.path.join(PROJECT_ROOT, "data/smplx_models"),
})

def create_video_single(path: str, output_dir: str, show_skeleton: bool = False) -> None:
    if not os.path.exists(path):
        raise ValueError(f"Input file {path} does not exist.")
    os.makedirs(output_dir, exist_ok=True)

    try:
        data = torch.load(path, map_location="cpu")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        raise e

    renderer = HeadlessRenderer(size=(1280, 720))
    renderer.playback_fps = 60.0

    smpl_layer = SMPLLayer(model_type="smpl", gender="male", device=C.device)

    # Expect single-sequence file format
    poses = data["pose"].numpy()
    trans = data["tran"].numpy()
    betas = data.get("betas", data.get("beta", None))
    
    # --- Limit number of frames to avoid OOM ---
    MAX_FRAMES = 2000

    if betas is None:
        T = poses.shape[0]
        betas = torch.zeros((T, 10), device=C.device)
    else:
        if isinstance(betas, np.ndarray):
            betas = torch.tensor(betas, device=C.device)

    if poses.ndim == 4 and poses.shape[1:4] == (24, 3, 3):
        print("Converting rotation matrices to axis-angle.")
        T = poses.shape[0]
        poses = Rotation.from_matrix(poses.reshape(-1, 3, 3)).as_rotvec()
        poses = poses.reshape(T, 24, 3)
    # Truncate to first MAX_FRAMES frames
    poses = poses[:MAX_FRAMES]
    trans = trans[:MAX_FRAMES]
    if betas is not None:
        betas = betas[:MAX_FRAMES]
    poses = torch.tensor(poses, device=C.device)
    trans = trans[:poses.shape[0]]
    trans = torch.tensor(trans, device=C.device)

    # --- Handle pose shapes robustly ---
    # Expected: (T, 24, 3) or (T, 72)
    if poses.ndim == 2:
        # Assume flattened axis-angle: (T, 24*3)
        T = poses.shape[0]
        poses = poses.reshape(T, 24, 3)
    elif poses.ndim == 3:
        T = poses.shape[0]
    else:
        raise ValueError(f"Unsupported pose shape: {poses.shape}")

    poses_root = poses[:, 0, :]
    poses_body = poses[:, 1:, :].reshape(T, -1)

    smpl_seq = SMPLSequence(
        poses_body=poses_body,
        poses_root=poses_root,
        betas=betas,
        smpl_layer=smpl_layer,
        trans=trans
    )
    smpl_seq.mesh_seq.color = (0.2, 0.6, 0.2, 1.0)

    renderer.scene.add(smpl_seq)

    output_file = os.path.join(output_dir, "single_sequence.mp4")
    renderer.save_video(video_dir=output_file, output_fps=60)

    renderer.scene.remove(smpl_seq)
    print(f"Saved video to {output_file}")
    
def create_video(gt_path: str, pred_path: str, output_dir: str, sequence: int, show_skeleton: bool = False, offset: bool = True) -> None:
    if sequence is None:
        raise ValueError("Please provide a sequence index to visualize.")
    if not os.path.exists(gt_path):
        raise ValueError(f"Ground truth file {gt_path} does not exist.")
    if not os.path.exists(pred_path):
        raise ValueError(f"Prediction file {pred_path} does not exist.")
    os.makedirs(output_dir, exist_ok=True)

    gt_pr_world_offset = 0.7 if offset else 0.0    # Visual offset in video between GT and prediction
    try:
        gt_data = torch.load(gt_path, map_location="cpu")
        pred_data = torch.load(pred_path, map_location="cpu")
    except Exception as e:
        print(f"Failed to load datasets: {e}")
        raise e

    renderer = HeadlessRenderer(size=(1280, 720))
    renderer.playback_fps = 60.0

    smpl_layer = SMPLLayer(model_type="smpl", gender="male", device=C.device)

    gt_poses = gt_data["pose"][sequence].numpy()
    gt_oris = gt_data["ori"][sequence].numpy()

    pr_entry = pred_data[sequence]
    pr_poses = pr_entry["pose"].numpy()

    # Handle both axis-angle (T,24,3) and rotation matrix (expected) (T,24,3,3) formats
    if pr_poses.ndim == 4 and pr_poses.shape[1:4] == (24, 3, 3):
        print("Converting rotation matrices to axis-angle.")
        T_pr = pr_poses.shape[0]
        pr_poses = Rotation.from_matrix(pr_poses.reshape(-1, 3, 3)).as_rotvec()
        pr_poses = pr_poses.reshape(T_pr, 24, 3)

    # Determine minimum length across gt_poses, gt_oris, and pr_poses
    T = min(gt_poses.shape[0], gt_oris.shape[0], pr_poses.shape[0])
    if T != gt_poses.shape[0] or T != gt_oris.shape[0] or T != pr_poses.shape[0]:
        print(f"Warning: Sequence {sequence} has inconsistent lengths \
                (gt_pose: {gt_poses.shape[0]}, gt_oris: {gt_oris.shape[0]}, pr_poses: {pr_poses.shape[0]}). \
                Truncating to {T} frames.")
        gt_poses = gt_poses[:T]
        gt_oris = gt_oris[:T]
        pr_poses = pr_poses[:T]

    gt_poses = torch.tensor(gt_poses, device=C.device)
    gt_oris = torch.tensor(gt_oris, device=C.device)
    pr_poses = torch.tensor(pr_poses, device=C.device)

    gt_poses_root = gt_poses[:, 0, :]
    gt_poses_body = gt_poses[:, 1:, :].reshape(T, -1)

    pr_poses_root = pr_poses[:, 0, :]
    pr_poses_body = pr_poses[:, 1:, :].reshape(T, -1)

    # Handle betas for gt and prediction
    gt_betas = gt_data.get("betas", None)
    if gt_betas is None:
        gt_betas = torch.zeros((T, 10), device=C.device)
    else:
        gt_betas = gt_betas[sequence]
        if isinstance(gt_betas, np.ndarray):
            gt_betas = torch.tensor(gt_betas, device=C.device)
        if gt_betas.shape[0] != T:
            gt_betas = gt_betas[:T]

    pr_betas = pr_entry.get("betas", None)
    if pr_betas is None:
        pr_betas = torch.zeros((T, 10), device=C.device)
    else:
        if isinstance(pr_betas, np.ndarray):
            pr_betas = torch.tensor(pr_betas, device=C.device)
        if pr_betas.shape[0] != T:
            pr_betas = pr_betas[:T]

    if show_skeleton:
        # Get joints for rigid bodies (rbs)
        _, gt_joints = smpl_layer(
            poses_body=gt_poses_body,
            poses_root=gt_poses_root,
            betas=gt_betas
        )

        selected_indices = [18, 19, 4, 5, 15, 0]
        gt_joints_selected = gt_joints[:, selected_indices]

        gt_rbs = RigidBodies(
            gt_joints_selected.detach().cpu().numpy(),
            gt_oris.detach().cpu().numpy()
        )
    
    # Create SMPL sequences
    gt_smpl_seq = SMPLSequence(
        poses_body=gt_poses_body,
        poses_root=gt_poses_root,
        betas=gt_betas,
        smpl_layer=smpl_layer,
        # Move the GT to the left for better visibility
        trans=torch.tensor([-gt_pr_world_offset, 0.0, 0.0], device=C.device).unsqueeze(0).repeat(T, 1),
    )
    gt_smpl_seq.mesh_seq.color = (0.8, 0.2, 0.2, 1.0) # GT = Red

    pr_smpl_seq = SMPLSequence(
        poses_body=pr_poses_body,
        poses_root=pr_poses_root,
        betas=pr_betas,
        smpl_layer=smpl_layer,
        # Move the prediction to the right for better visibility
        trans=torch.tensor([gt_pr_world_offset, 0.0, 0.0], device=C.device).unsqueeze(0).repeat(T, 1),
    )
    pr_smpl_seq.mesh_seq.color = (0.2, 0.2, 0.8, 1.0) # Prediction = Blue

    # Video output
    renderer.scene.add(gt_smpl_seq)
    if show_skeleton:
        renderer.scene.add(gt_rbs)
    renderer.scene.add(pr_smpl_seq)

    output_file = os.path.join(output_dir, f"seq{sequence}.mp4")
    renderer.save_video(video_dir=output_file, output_fps=60)

    renderer.scene.remove(gt_smpl_seq)
    if show_skeleton:
        renderer.scene.remove(gt_rbs)
    renderer.scene.remove(pr_smpl_seq)
    print(f"Saved video to {output_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-path", help="Define the source of ground truth data", type=str)
    parser.add_argument("--pred-path", help="Define the source of predicted data", type=str)
    parser.add_argument("--output-dir", help="Define the output dir for the media", type=str)
    parser.add_argument("--sequence", help="Sequence index to visualize, e.g., --sequence 2", type=int)
    parser.add_argument("--show-skeleton", help="Whether to show the skeleton (rigid bodies) in addition to the SMPL mesh", action="store_true")
    parser.add_argument("--no-offset", help="Whether to disable the offset between ground truth and prediction for overlap view", action="store_true")
    parser.add_argument("--single-path", help="Path to a single dataset file to visualize", type=str)
    args = parser.parse_args()

    if args.single_path is not None and args.output_dir is not None:
        create_video_single(args.single_path, args.output_dir, show_skeleton=args.show_skeleton)
    elif args.gt_path is not None and args.pred_path is not None and args.output_dir is not None:
        create_video(args.gt_path, args.pred_path, args.output_dir, args.sequence, show_skeleton=args.show_skeleton, offset=not args.no_offset)
    else:
        print("Please provide either --single-path and --output-dir OR --gt-path, --pred-path, --output-dir")
        raise ValueError("Missing required arguments.")