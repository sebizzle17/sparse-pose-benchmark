import os
import numpy as np
from aitviewer.configuration import CONFIG as C
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.viewer import Viewer

if __name__ == "__main__":
    # Configuration
    C.update_conf({
        "smplx_models": "/Users/sebas/git/bachelor_thesis/data/smplx_models",
        "datasets": {
            "amass": "/Users/sebas/git/bachelor_thesis/data/AMASS"
        }
    })

    # Viewer setup
    viewer = Viewer()
    viewer.run_animations = True
    viewer.playback_fps = 60.0
    viewer.scene.camera.position = np.array([10.0, 2.5, 0.0])

    # Load and display SMPL sequences from AMASS
    NUM_SEQUENCES = 10
    OFFSET_DISTANCE = 1.5
    sequence_count = 0

    for root, _, files in os.walk(C.datasets.amass):
        for file in sorted(files):
            if not file.endswith(".npz"):
                continue

            npz_path = os.path.join(root, file)
            print(f"Loading {npz_path}")
            try:
                smpl_layer = SMPLLayer(
                    model_type="smplx",
                    gender="neutral",
                    device=C.device,
                )

                color = (149 / 255, 85 / 255, 149 / 255, 0.5)
                seq = SMPLSequence.from_amass(
                    npz_data_path=npz_path,
                    smpl_layer=smpl_layer,
                    fps_out=60.0,
                    color=color,
                    name=f"AMASS Seq {sequence_count}",
                    show_joint_angles=False,
                )

                offset = np.array([OFFSET_DISTANCE * sequence_count, 0.0, 0.0])
                seq.trans = seq.trans + offset
                seq.redraw()

                viewer.scene.add(seq)
                sequence_count += 1
                if sequence_count >= NUM_SEQUENCES:
                    break
            except Exception as e:
                print(f"Failed to load {npz_path}: {e}")
        if sequence_count >= NUM_SEQUENCES:
            break

    viewer.run()