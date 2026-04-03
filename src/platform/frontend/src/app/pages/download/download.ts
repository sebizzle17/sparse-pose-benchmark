import { Component, AfterViewInit, inject } from '@angular/core';
import { marked } from 'marked';
import { API_BASE_URL } from '@app/shared/config';
import { HttpClient } from '@angular/common/http';
import { AuthService } from '@app/services/auth';

@Component({
  selector: 'app-download',
  templateUrl: './download.html',
  styleUrls: ['./download.scss'],
})
export class Download implements AfterViewInit {
  renderedHtml = '';

  readonly MARKDOWN_SOURCE = `
# General Information
* World Frame: right-handed, X right, Y up, Z forward (same as DIP-IMU, TotalCapture, PIP, Hidden Dataset; different to UIP-DB)
* Sampling rate is 60 Hz

## Preprocessing
We adopt the common six-IMU configuration used in prior work, corresponding to the SMPL joints [18, 19, 4, 5, 15, 0]. For datasets without real IMU measurements, inertial signals are synthesized via forward kinematics. Joint orientations are obtained directly from the SMPL kinematic chain, while accelerations are computed from second-order finite differences of mesh vertex trajectories at the corresponding sensor locations.

For synthetic datasets, IMUs are assumed to be rigidly attached to the body with fixed local offsets relative to the underlying joints. Sensor-to-joint offsets are provided by the dataset where available (e.g. UIP-DB); otherwise, offsets are estimated as the mean relative position between joints and corresponding mesh vertices in the local joint coordinate frame. In addition, ideal inter-sensor distances are synthesized to emulate UWB measurements, following the UIP preprocessing pipeline. All datasets are converted into a unified representation to ensure consistent downstream processing and evaluation.

# Training
Any dataset may be used, but if a dataset other than the STANDARD is chosen, this must be stated explicitly. The details of preprocessing, fine-tuning, and additional simulations are left to the user. The definition of the validation split is also up to the user, provided that it is carved out of the training data and does not overlap with the test set.

## STANDARD Training
The following datasets define the STANDARD training set:
1) AMASS
	* Get the datasets under the Download section of https://amass.is.tue.mpg.de
	* You can use the following datasets: \`["ACCAD", "BMLhandball", "BMLmovi", "BMLrub", "CMU", "CNRS", "DFaust", "EKUT", "EyesJapanDataset", "GRAB", "HDM05", "HUMAN4D", "HumanEva", "KIT", "MoSh", "PosePrior", "SFU", "SOMA", "SSM", "TCDHands", "Transitions", "WEIZMANN"]\`
	* Explicitely REMOVED are: \`["TotalCapture", "DanceDB"]\` 
2) UIP-DB Training set
	* Get the training set via the link in the 'Download' section of https://github.com/eth-siplab/UltraInertialPoser?tab=readme-ov-file#dataset
	* Download and use only \`train.pt\`
3) GIP-DB Training set
	* Get the training sets on https://github.com/eth-siplab/GroupInertialPoser
	* Download and use the \`train.pt\` from both person1 and person2, as well as the inter-person distances.
4) Hidden Dataset training set (https://github.com/sebizzle17/sparse-pose-benchmark)

## Other Training
Other datasets are not expected but possible, and have to be declared on upload. It is forbidden to use any subset of the test sets.

# Testing
## STANDARD Testing
The following datasets define the STANDARD Testing set:
1) UIP-DB test-set (https://github.com/eth-siplab/UltraInertialPoser?tab=readme-ov-file#dataset)
2) TotalCapture (DIP-calibration, http://dip.is.tue.mpg.de)
3) AMASS: \`["DanceDB"]\` (https://amass.is.tue.mpg.de)
3) GIP-DB test-sets (https://github.com/eth-siplab/GroupInertialPoser)
4) Hidden Dataset test set (https://github.com/sebizzle17/sparse-pose-benchmark)

These datasets have to be downloaded, then either preprocessed with the provided \`preprocess.py\` script or done yourself, and finally evaluated on your model, and then uploaded on the website. The preprocessing can be adapted, as long as the ground truth is **not** used. For the heldout test-dataset, no ground truth (pose, trans) is provided.

Notes:
* Preprocessing calculates UWB distances synthetically by raw euclidean distance.
* The AMASS sequences should be read in ascending order, as this provides clarification of evaluation order.

What you have to do:
1. Download and unzip the folder \`benchmark\`, which includes a dockerfile and \`preprocess.py\`
2) Download the calibrated TotalCapture
	* You can download it [here](https://dip.is.tue.mpg.de/) (we use the version provided by the DIP authors). Click \`ORIGINAL TotalCapture DATA W/ CORRESPONDING REFERENCE SMPL Poses\` and place the \`.pkl\` files under \`/data/DIP_TotalCapture\`
3) Download the original TotalCapture (if you want to execute PNP as it was done in the paper)
	* Download the TotalCapture dataset from [here](https://cvssp.org/data/totalcapture/). You need to download all Subjects of \`'The real world position and orientation'\` under \`'Vicon Groundtruth'\` on the website and unzip them. Place the folders \`S1, S2, ...\` under \`/data/original_TotalCapture\`
4) Download UIP-DB
	* Get the test set via the link in the 'Download' section of [Ultra Inertial Poser/UIP](https://github.com/eth-siplab/UltraInertialPoser?tab=readme-ov-file#dataset)
	* Download \`test.pt\` and put it under \`/data/UIP_DB\`
5) Download the SMPL-H version of [DanceDB of AMASS](https://amass.is.tue.mpg.de) and put the unzipped folder under \`/data/AMASS\` 
6) Download GIP-DB
	* Get the test sets at https://github.com/eth-siplab/GroupInertialPoser
	* Download it and put the whole folder under \`/data/GIP\`, such that it results in \`/data/GIP/test\` and train respectively.

The final structure, to use preprocess.py without issues or reconfiguration, should look like this:

\`\`\`txt
...
├── data
│   └── smplx_models
│       └── smpl
│            └── SMPL_MALE.pkl
│            └── ...
│   └── DIP_TotalCapture
│       └── s1_acting1.pkl
│       └── s1_acting2.pkl
│       └── ...
│   └── original_TotalCapture
│       └── S1
│       └── S2
│       └── ...
│   └── UIP_DB
│       └── test.pt
│       └── train.pt
│   └── GIP
│       └── test
│            └── person1
│            	  └── test.pt
│            	  └── train.pt
│            └── person2
│            	  └── ...
│   └── AMASS
│	    └── DanceDB
│            └── DanceDB
│            └── LICENSE.txt
│   └── HiddenDataset
│       └── test.pt
│       └── train.pt
└── preprocess.py
\`\`\`

6) Make sure you have Docker or an environment similar to PIP/UIP installed and ready
7) cd into \`/benchmark\` or copy the files to your data folder, configure the \`config.py\`
8) build and start the Docker or use e.g. PIP/UIP env
\`\`\`
docker build --no-cache -t benchmark -f docker/Dockerfile .
docker run --rm -it pip-env
\`\`\`
9) Run the script with \`python preprocess.py\`, and potentially exit the docker with \`exit\`.
9) Use the created .pt files that are under \`/data/preprocessed\`
10) Make your predictions, save them as \`.pt\`files in the defined format below
11) Upload them under [Upload] by uploading each \`<dataset>.pt\` prediction in its seperate section. 

## Given input
This is the format of the test-datasets after \`preprocess.py\` was successfully executed with this order of insertion, where N=number of sequences, T=number of frames for that sequence.

Each PyTorch file contains a dict with keys \`["acc", "ori", "pose", "tran", "betas", "gender", "vuwb", "offset"]\`. The GIP-DB dataset additionally contains  the key \`["vuwb_2person"]\`.

* \`acc\`
	* List [Tensor], length = N
	* Each tensor: shape (T, 6, 3)
* \`ori\`
	* List [Tensor], length = N
	* Each tensor: shape (T, 6, 3, 3)
* \`betas\`
	* List [Tensor], length = N
	* Each tensor: shape (10,)
* \`gender\`
	* List [str], length = N
	* Each value is "male", "female" or "neutral". If unknown, it is "male".
* \`vuwb\`
	* Either \`None\` or List [Tensor], length = N
	* Each tensor: shape (T, 6, 6)
* \`offset\`
	* Either \`None\` or List[Tensor], length = N
	* Each tensor: shape (6, 3)
* \`vuwb_2person\`
	* Either \`None\` or List[Tensor], length = N
	* Each tensor: shape (T, 12, 12)


## Expected output
Create one PyTorch file (.pt) per dataset (e.g., totalcapture.pt, uip_db.pt, ...). Please create two files for GIP (gip_person1.pt, gip_person2.pt). The exact name does not matter.
Each file must be a dict saved in the same order as the sequences were given. Units are in meters, radians, seconds. N=number of sequences, T=number of frames for that sequence.

Each PyTorch file contains a dict with keys {0: ..., 1: ..., ..., (N-1): ...} where the elements are again a dict with keys \`["pose", "tran", "betas", "gender"]\`
Example:
\`\`\`python
{
	0:	{
		'pose': ...
		'tran': ...
		'betas': ...
		'gender': ...
	}
	1:  {
		'pose': ...
		'tran': ...
		'betas': ...
		'gender': ...
	}
	...
}
\`\`\`

* \`pose\`
	* tensor: shape (T, 24, 3, 3)
    - Representation: rotation matrices (one 3×3 matrix per joint)
* \`tran\`
	* Tensor: shape (T, 3) 
    - Global pelvis translation (same T as the corresponding pose)
    - For datasets without translation provide zeros of matching length
* \`betas\`
	* Tensor: shape (10,)
	* dtype=torch.float32
	* If not provided or corrupt, it is replaced with zero tensor. It is what you assumed about the shape. Best case, this is copied from the downloaded dataset.pt. But if your model does not use it, return list of zeroes.
* \`gender\`
	* str
	* Each value is "male", "female" or "neutral" (case-sensitive!). It is what you assumed about the gender. Best case, this is copied from the downloaded dataset.pt. But if your model does not differentiate between gender, output "male" for all sequences.
	* If not provided or corrupt, it is assumed "male"

Minimal example to construct the .pt file:
\`\`\`python
import torch
N = 3 # Number of sequences

poses = [torch.zeros(Ti, 24, 3, dtype=torch.float32) for Ti in T_list]
trans = [torch.zeros(Ti, 3, dtype=torch.float32)     for Ti in T_list]
betas = [torch.zeros(10, dtype=torch.float32) for _ in range(N)]
genders = ["male", "female", "male"]

# Build payload in prediction format
payload = {
    i: {
        "pose": poses[i],
        "tran": trans[i],
        "betas": betas[i],
        "gender": genders[i],
    }
    for i in range(N)
}
torch.save(payload, "totalcapture.pt") # arbitrary filename 
\`\`\`

# Metrics
The mean of these metrics is taken over the frames, not over the sequences (micro-mean). 
The standard deviation of these metrics is the mean across joints of the standard deviation across frames for each joint.

The following metrics are captured:
* Angular Error
	* This is the Joint Global Angle Error where the hands are ignored, in degrees.
	* Ignored joints = [7, 8, 20, 21, 22, 23] (feet, wrists, hands)
* SIP Error
	* Angular Error over the the main limbs (arms and legs), in degrees.
	* Joints  = [1, 2, 16, 17] (hip+shoulders)
* Joint Positional Error
	* The average Euclidean distance between predicted and true joint locations after aligning the root (pelvis) of the predicted pose to the root of the ground-truth pose (in both position and orientation), in cm. Includes all joints.
* Jitter Error (Relative)
	* Predicted mean motion jerk of all body joints in km/s^3
	* Ignored joints = [7, 8, 20, 21, 22, 23] (feet, wrists, hands)
* Absolute Jitter
	* Same as jitter, but using root translation (global positions)
* (Translational) Drift
	* Only calculated if global translation provided (using the root joint)
	* Mean root translation error per second (m/s), using a time window size of 1s
	* Measures how predicted root translation diverges from ground truth over time.
* Translation Error (2m + 5m)
	* Only calculated if global translation provided (using the root joint)
	* Mean root translation error (in m) over spatial windows where the ground truth moves 2 m (resp. 5 m)
* Foot Penetration Depth
	* Percentage of frames that the predicted mesh penetrates the ground, which is defined as the lowest point of the ground truth mesh.
* Foot Sliding Distance
	* Ground-plane path length (in cm) of the foot contact point during stance (= low height & low speed); averaged over stance segments and feet.
	* Considered low speed when v <= 0.01 m/frame = 0.6 m/s
	* Calculated after root alignment
	* Relevant joints considered are [7, 8, 10, 11] (ankles, feet)
* Velocity Error
	* Mean per joint velocity error in world space
	* Including all joints, in m/s

# Known problems
* TotalCapture: If you use the original IMU data (Gyro, Magnometer) from the TotalCapture website, 
the sequence 's5_acting3' is not present in the TotalCapture-DIP version, 
also ['s2_freestyle1', 's2_freestyle3', 's3_acting1', 's3_acting3', 's3_freestyle1', 's3_freestyle2', 's3_freestyle3', 's4_acting3'] 
are not present in the AMASS-TotalCapture set and should therefore not be included in the output. There may be more poses not listed here also affected by this. 

* AMASS: We read the AMASS dataset sorted to ensure compatibility, this may be missing in your implementation. Example: 
\`\`\`python
for ds_name in ds_names:
	for npz_fname in tqdm(sorted(
			glob.glob(os.path.join(
			paths.raw_amass_dir, ds_name, ds_name, '*/*_poses.npz')))):
		data = ...
\`\`\`
`;

  private http = inject(HttpClient);
  private auth = inject(AuthService);

  async ngAfterViewInit(): Promise<void> {
    this.renderedHtml = await marked.parse(this.MARKDOWN_SOURCE);
    setTimeout(() => {
      document
        .querySelectorAll<HTMLAnchorElement>('a[data-download]')
        .forEach(a => {
          a.addEventListener('click', (e) => {
            e.preventDefault();
            const name = a.getAttribute('data-download');
            if (name) {
              this.downloadAuthenticated(name);
            }
          });
        });
    });
  }

  downloadAuthenticated(name: string): void {
    this.auth.checkLoginStatus();

    this.http.get(
      `${API_BASE_URL}/download/${name}`,
      {
        responseType: 'blob',
        headers: {
          Authorization: `Bearer ${this.auth.getToken()}`,
        },
      }
    ).subscribe({
      next: (blob: Blob) => {
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${name}.zip`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.URL.revokeObjectURL(url);
      },
      error: (err) => {
        console.error('Download failed:', err);
        alert(err?.error?.error || 'Download failed.');
      }
    });
  }
}
