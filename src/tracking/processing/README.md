# IMU-UWB Data Processing
Note: This code uses the SMPLX library with custom modifications to support the calculation of vertex orientations,
implemented by Dominik Hollidt, SIP Lab ETH Zurich (see https://github.com/DominikVincent/smplx)

# General
This README is split up into two parts: 
1) Using the Pipeline. There you get guided through what you should execute, IF you have the exact same setup and assumptions as we had.
2) Understanding the Pipeline. Here is noted, what each part does in more details, but rather conceptually than execution wise. Here you find information to how to change the pipeline if you do anything other than I did.

This README was largely written by Sebastian Hubold. Do not hesitate to contact me for any unclarities shubold@ethz.ch / sebastianhubold@gmail.com.

# 1. Using the Pipeline

## Installation
1) Install conda and create environment with `conda env create -f mocap_env.yml`

2) Use it with `conda activate mocap`

To install the custom smplx code, cd into /smplx
(If you use an environment that already has smplx installed, first do `conda uninstall smplx` and/or `pip uninstall smplx`)

then
```bash
cd smplx
python setup.py install
pip install -e .
pip install aitviewer
```
Note: aitviewer got removed on my machine, thats why reinstalling was needed.

## Pre-Process Data
You find the scripts for preprocessing in `src/tracking/uwb_wearables/recording/processing`, specifically `main.py`, `process_rosbags.py` which executes `UWBProcessor` and `IMUProcessor` (which you can also run on already existing/imported data - it overwrites the predictions). 

Example:
```bash
# Extract values of the raw rosbags, has to be done just once
python3 main.py

# Takes in the UWB calibration sequence (moving sensors from one corner to the other) and creates a .csv with the RANSAC values. Has to be once per session.
python3 generate_calibration.py /path/to/rosbag/calibrationsequence

# Processes rosbags, creates the processed_imu.csv and other files. You can activate flags for plotting, how to fill values (value/nan), and have to set the path to the calibration file. I recommend using the "Copy Path" function throughout this, as well as using the absolute path. 
# Important: Change the number of devices in init of IMUProcessor and the number/values of the available UWB endpoints in init of UWBProcessor.
python3 process_rosbags.py --imu-plot --imu-fill value --uwb-plot --uwb-fill value --calibration /path/to/calibration.csv path/to/rosbag/of/recording

# If you did process_rosbags.py on another device, you can here change behaviour and execute again. Note that this process_imu.py was already called in process_rosbags.py
python3 utils/process_imu.py -f value -n 6 /Users/sebas/git/t-bt-2025-benchmarkingSparseInertialPoseEstimation-SebastianHubold/data/HiddenDataset/imu_uwb_opt/raw_data/XX01
```
- Check the available flags and commands in the `README` or `__main__` of `/recording` or `/recording/processing`.

- *IMPORTANT*: If you come back and change anything in the estimators, that changes the dataset, you need to execute `raw_imu.py` and `sync.py` of this pipeline again (you find this further down)! Otherwise the affects are not seen, as these functions create new files that are used later on.
- If for some reason you still work on the old/big Ubuntu laptop where the trackpad barely works, or any other laptop that *might* have python 2.x installed, make sure to execute everything with `python3 ...`. With other words, only python >= 3 works.

## Process Data
### Initialize
Set paths in `config.py`
I recommend executing everything in a directory where `../data/smplx_models` exists with smpl model files! This is the default for aitviewer, and it can be painfully hard to change the config, even though it should work easily.

Tip: I recommend having the `info.csv` open in another tab/split screen, and setting the values there when you need to change them instead of in the code.
Each code file imports `info.csv` automatically.

Example for one person (XX03 is your sequence name)
```csv
XX03, XX03,  0, 1,  0,   1,  0,  0,      0,      0,      -1
```

Note that in the `info.csv` the columns `person1` and `take` should be the same name. This is just because of backwards compatibilty.

### .bvh to .npz
Only needs to be run once. Process all Xsens `.bvh` files in a folder to SMPL `.npz` files
```bash
python xsens2smpl.py
```

### For each smpl sequence, find the jump
It automatically finds the highest point (z-up) +-1000 frames after defining what gets cut from the front and back.
```bash
python process_smpl.py
```
Set the indices `cut_front`, `cut_back` in `info.csv`.
Set paths `raw_smpl`, `cut_smpl` in config.

### Process sensor data
Map imu2uwb & resample to 60Hz IMU
Needs to be run once per sequence, or after data changes.
```bash
python raw_imu.py
```
processes `/raw_data`, saves `imu_60hz.csv` and `map_imu_uwb.csv`. Set paths. Use flag `--dir-eval`, which automatically processes all sequences in the directory, when the paths are configured corectly in config.

### Filter out UWB gaps
```bash
python filter_uwb.py
```
This fills the distance_filt in processed_uwb.csv with gt data, if there is a sensor gap.
Everything above that is considered such bad data, that it should be removed. You get a warning.

## Synchronize each IMU-UWB and SMPL GT pairs

### synchronize all together

Synchronize the SMPL and IMU by the init jump. Needs to be re-run if you change any sensor data! Set the info.csv values `opt_front` and `opt_end`. Come back later if you notice its not perfectly in Sync, then you can use `manual_offset`. 
Manual offset: positive -> shift SMPL pose forward in contrast to OptiTrack, negative -> backwards.

```bash
python sync.py
```
Use flag `--dir-eval`, which automatically processes all sequences in the directory, when the paths are configured corectly in config.

### Get the T-pose window
Get the T-pose frames, or any not moving seconds, by setting the start_idx and end_idx.
Try to get a long but stable window where nothing moves. May be not used depending on how you want to correct your sensor/GT orientations.
```
python t_pose_calibration.py
```

### Get the associated SMPL beta parameters
Set the values in `shape.csv` for each sequence (may repeat itself).

We use VirtualCaliper (https://virtualcaliper.is.tue.mpg.de) to get the shape parameters.
If you use macOS on ARM, you can directly use it; otherwise install according to the GitHub. 
```
cd tracking/VirtualCaliper
./BodyCreator-macOS.sh
```

Follow the instructions, set the height and weight as arguments, 
click Export, choose the male or female version,
and copy the beta list into shape.csv together with height, weight, gender.

### Add the corresponding UWB, save together
Re-ordering and transformation of Xsens, OptiTrack, post-processing of UWB, synthesis of everything for comparison. Toggle the `if True: ...` if you want to enable or disable features, everything is inside the `save()` function. It calls the others in this file. 
- Important Note: Many functions, that are not called by `save()`, are deprecated. They are not checked and may assume other axis or were simply wrong. 

```bash
python optimize_and_compare.py
```

Notes:
- There are 3 world frames: Xsens world (y-up), OptiTrack (z-up) and "vis" (just 90° rot of optitrack, only for y-up visualization like in aitviewer). All the variables are usually called x_wo, x_wx or x_vis to distinguish them. R_a_b means "from a to b" ($v^b = ^bR_a v^a = R_a^b v^a$)
- For each new sequence, use `--fast` to check if everything is more or less as expected, namely body looks the correct way, everything looks the same direction
- Use `--full` to do the full optimization over the sequence. Will take quite some time. Does *not* include the synthetic values, better do this in another run.
- Use `--synth` to calculate all synthetic values (including graphics for synth acceleration and export)
- Use no flag to do a basic 1000 frames optimization
- Use `--flush-root` or `--flush-limbs` to re-do the optimizations for the root and limbs respectively for 1000 frames, if you did change anything that could affect the result of these optimizations. Not needed for `--full`.
- set the `if True: ...` as desired, e.g. for the visualization or other optimization methods. Everything that is called in `save()` can be used, but other functions will most definitely not be correct.
- If you get a `KeyError: '36168 is not a file in the archive'`, delete the `uwb_dict.npz` file in `/results`.
- Use `--dir-eval <Seq1,Seq2,...>`, which automatically processes all sequences. Pay attention that it always uses the settings.gender config and does not automatically change. So better do one run for male, and one run for female. 


### Generate plots
Generates plots for all saved errors, or just statistics in terminal. Saves under `results_dir/figs` (config) or directly in the sequence directory.
Only works if the data collection in the pipeline, especially in `optimize_and_compare.py` are not commented out, and was run with `--metrics` (or `--full`). These functions were used to generate the plots and stats for the thesis.
```
python metrics_eval.py
```

#### Save as .pt to meet the correct form
This is probably something you have to adjust yourself, as everybody has different needs. 
```bash
python save_pt.py
```


## Extra scripts (not tested)

### Get the vertices index of sensor location 
```bash
python get_V_idx.py
```

### show vertex orientations of SMPL
```bash
python define_coordinate_frames_smpl.py
```

### Create .pkl file
I had issues with the .pkl file format for SMPL, caused by sparse matrices. 
Maybe it was about the version of aitviewer/smpl, but this fixed it.
```bash
python smpl_pkl_torch_converter.py
```

# Understand the pipeline
This whole pipeline was built with the goal, not having to do a T-pose and also assuming a perfect T-pose. It does everything in a way, that you can just start recording in an arbitrary pose, do one sync movement (for convenience), and the output is still correct, assuming you have ground truth data. The only thing we currently need are some frames of no movement at the beginning, to once aling the sensor orientations with the ground truth. You could also do this mid-movement, but of course this would be subject to noise.

### Pre-Processing
`src/tracking/uwb_wearables/recording/processing/process_rosbags.py`
`src/tracking/uwb_wearables/recording/processing/utils/orientation_estimator.py`

Apart from the matching, filtering etc. we have the correction of the acc, gyro, and especially orientation estimation that is happening here. Note that we sometimes have the same function calls directly after each other. One is for the real data, one is for the "ground truth simulated data", meaning we do the same calculations but with ground truth data to simulate a more drift-free and accurate version, just for comparison.

First you need to know the axis we are working with.

    (when looking on top of the sensor (bird view), main arrow pointing up, USB-C port is located down)

    SENSOR AXIS: 
            X
            |
            |
       Y ---o Z

    RIGID BODY OPTITRACK AXIS:
       X ---o Z
            |
            |
            Y

With this we derive the rotation between rb and sensor.
R_rb_sensor = np.array([
    [0, -1, 0], 
    [1, 0, 0], 
    [0, 0, 1.0]
]).T

We will use a VQF. The VQF expects local sensor data, and outputs
the expected orientation of these sensors in the ENU (East North Up) frame.

As we later want to correct the orientation estimation with the rigid body world orientations, we transform the local measurements into the RB frame, estimate the orientation with VQF, and then get the rotation from ENU to world with the rigid body ground truth orientations. Meaning if we input the information we would have from the rigid body perspective, we get out the orientations for this rigid bodies.

So we transform the acc and gyro into the rigid body frame.
These steps are done in `_transform_inputs`
```
acc_rb = R_sensor_rb * acc_sensor
gyro_rb = (same)
```
Then the estimations of the rigid body frame orientations are done in `estimation_method`. 
q = VQF(acc_rb, gyro_rb)

As q is now the orientation of rb in ENU frame, we calculate the ENU->World rotation given some ground truth data. (`_transform_orientation`). We do this by averaging over frames where the person is not moving (find automatically with `find_calm_frames`, but ideally the person should not move at the beginning when the record button is pressed), where we max the first 500 frames.

$$q_{ENU}^W = \bar q_{\text{align}}$$
$$q_{\text{align}}^{(k)} = q_{RB}^{W \ (k)} \otimes \left(q_{RB}^{ENU \ (k)}\right)^{-1}$$
And finally, the sensor rotation in world space is
$$q_{S}^{W,(k)} = q_{ENU}^W \otimes q_{S}^{ENU \ (k)}$$
$$q_{S}^{ENU} = q_{RB}^{ENU} \otimes q_{S}^{RB}$$

Note that for the last steps we do not do the q_S_RB transform again. We instead assume that from now on, the sensor data is in rigid body format. So the datafiles now actually are not sensor-aligned anymore. 

The global linear acceleration without gravity are computed in `_calculate_world_acceleration`. Conceptually it does $$a^{W} = q_{S}^{W} \otimes a^{S} \otimes (q_{S}^{W})^{-1} - \mathbf{g}$$
where be just rotate the local sensor acceleration (expressed in rb frame), such that the accelerations are global with the help of the just calculated world rotations.

Summary:
- local sensor data in the export is untouched (ax, ay, ...)
- global acceleration and global orientation is estimated and exported, but in the frame of the rigid bodies (just axis swap)
- there is also a gt-rotated version exported for comparison.


Then the pipeline continues with cutting the SMPL pose, syncing etc. which is self-explanatory. If you need more details about how the imu is resampled or anything similar, please look directly in the source files. They are not of conceptual importance regarding this explanation.

The final step is `optimize_and_compare.py` where we do the final transformations. Have a look at the `save()` function, it should be structured clearly and only call other functions.
We start with the xsens world to optitrack world rotation. Apart from the axis swap that is needed (y-up to z-up, `_r_swap`), depending on where the xsens calibration started we have to rotate the person on the horizonta. plane. 

The xsens axis are originating at the right heel of the calibration N-pose sequence, where as the Optitrack world is originating from the calibration triangle. Depending on where your person started, we approximately correct the person into the correct orientation with multiple `_r_90` rotations. This may change for every participant! Even though this is just estimated visually, we will later optimize this manual orientation alignment. 
This is the part you most definitely have to adjust the code, depending on how the room and your structure/procedure is built/executed.

The translation is just taken from the optitrack position of the pelvis. Note that a new order [1,2,4,5,3,0] of the sensors is already enforced at the beginning of the `save` function.

Now we already switch to the `vis` frame, which is just a 90° rotation of the optitrack world to be y-up.

After this we start with the root rotation and translation optimization, 
which tries to find a translational offset and rotation for the SMPL pose, such that the error from the mesh points to the optitrack positions are minimized. (`root_optimization_ik`)

Then we start the limb pose optimization, which finds for some joints (defined in code) the optimal rotation, such that the distance between the meshpoints and the optitrack positions are minimized. Note that this is found for every frame. (`optimize_limb_pose_sequence`)

Both optimizations are saved as a file to not redo this again on the next run.

Then we get to the orientations. As both sensor and rigid bodies are in the rigid body axis format and already aligned, we can apply all functions to both. We start with just doing a static rotation fix to get to the expected SMPL joint orientations, which are x left z forward y up. (`correct_rot_static`)

At this point, orientations could already be finished. But we also do the variant of using vertex orientations of the SMPL body to correct the orientations. The vertex orientations are calculated with an extension of the SMPL-X library. We align the sensor/rb orientations, such that for some defined frame (e.g. T-pose) they are equal to the vertex orientations. (`correct_rot_with_vertex`)

Thats it with the important functions.

Final notes
- We have some more for drift calculation, ground height estimation, yaw pitch roll, but nothing more that fundamentally changes the data
- Optitrack/GT positions do not have to be changed, they are already in Optitrack world frame
- Use CTRL+F, the last file has >2k lines of code


