from smpl import get_smpl_model
import src.config as config
from rotation_conversions import matrix_to_axis_angle, rotation_6d_to_matrix
import os
import torch

def correct_umotion_output(data_dir: str) -> None:
    """
    Converts a saved tracker result (.pt) into {pose, tran, betas, gender}.
    """

    results = {}
    for file in sorted(os.listdir(data_dir)):
        if file.endswith(".pt") and file[:-3].isdigit():
            # get i by removing .pt and converting to int
            i = int(file.replace(".pt", ""))
            print("got int i", i)
            path = os.path.join(data_dir, file)

            data = torch.load(path, map_location="cpu")
            gender = "male"
            betas = None

            # 1. Extract y_pred (shape [T, n_target_joints * 6])
            y_pred = data.get("y_pred", None)
            if y_pred is None:
                raise ValueError(f"File {path} does not contain 'y_pred' key")

            T = y_pred.shape[0]

            # 2. Load SMPL model
            smpl_model = get_smpl_model(gender or "male")

            # 3. Reconstruct rotation matrices
            target_joints = config.masks.target_joints
            ignored_joints = config.masks.ignored_joints

            poses_glb = torch.zeros((T, 24, 3, 3), dtype=torch.float32)
            rot_mats = rotation_6d_to_matrix(
                y_pred.view(-1, len(target_joints), 6)
            ).view(-1, len(target_joints), 3, 3)
            poses_glb[:, target_joints] = rot_mats

            # 4. Make sure rotations are orthonormal
            U, _, Vh = torch.linalg.svd(poses_glb)
            poses_glb = torch.einsum("bnij, bnjk -> bnik", U, Vh)

            # 5. Convert to local rotations (axis-angle)
            poses_local = smpl_model.get_local_pose_from_global_pose(poses_glb)
            poses_local = matrix_to_axis_angle(poses_local)

            # Fill ignored joints with identity (no rotation)
            poses_local[:, ignored_joints] = 0.0

            # 6. Compute SMPL forward pass to get joints (and implicitly translations)
            with torch.no_grad():
                smpl_out = smpl_model(pose=poses_local, shape=torch.zeros(10))
                motion_joints = smpl_out["joints"]
                poses_final = smpl_out["poses"]
                assert motion_joints is not None, "SMPL model did not return joints"
                assert poses_final is not None, "SMPL model did not return poses"

            # We can take the pelvis (joint 0) as translation
            tran = motion_joints[:, 0, :].clone()
            
            # assert all assumed shapes
            assert poses_final.shape == (T, 24, 3, 3), f"poses_final shape mismatch: {poses_final.shape}"
            assert poses_glb.shape == (T, 24, 3, 3), f"poses_glb shape mismatch: {poses_glb.shape}"
            assert tran.shape == (T, 3), f"tran shape mismatch: {tran.shape}"

            # 7. Pack into output format
            out = {
                "pose": poses_final,  # (T, 24, 3, 3) v1 = poses_glb
                "tran": tran,       # (T, 3)
                "betas": betas if betas is not None else torch.zeros(10, dtype=torch.float32),
                "gender": gender or "male",
            }
            results[i] = out

    results = {k: results[k] for k in sorted(results.keys())} # Sorting
    torch.save(results, "corrected_umotion_output.pt")
    print(f"Corrected {len(results)} sequences.")

if __name__ == "__main__":
    dir = "results/uip/"  # dir containing the .pt files
    correct_umotion_output(dir)