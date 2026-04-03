import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from vqf import VQF, offlineVQF
from scipy.signal import butter, filtfilt, savgol_filter
from .finite_differences import get_linear_acceleration, get_rotational_velocity
import pyarrow
from scipy.spatial.transform import Rotation

R_rb_sensor = np.array([
    [0, -1, 0], 
    [1, 0, 0], 
    [0, 0, 1.0]
]).T

class OrientationEstimator:
    Ts = 1/104  # Class constant for sampling rate
    g = 9.81 # in ms^2
    # gyro data is already in rad/s
    
    def __init__(self, df: pl.DataFrame, use_synth_mag: bool = False):
        self.df = df
        self.estimation_method = self._estimate_vqf  # Default method
        self.lp_cutoff = 15  # Default cutoff frequency in Hz
        self.filter_order = 4  # Default filter order
        self.use_synth_mag = use_synth_mag

    def estimate_orientation(self):
        # Sort the DataFrame by device and timestamp
        self.df = self.df.sort(['device', 'timestamp'])
        
        # Apply the processing function to each group
        self.df = self.df.group_by('device').map_groups(self._process_group)

        # Second pass: Apply correction based on mean acceleration
        if 'x_gt' in self.df.columns:  # Only if ground truth data is available
            print("Applying second pass correction")
            self.df = self.df.group_by('device').map_groups(self._apply_second_pass_correction)


    # def _process_group(self, group: pl.DataFrame) -> pl.DataFrame:
    #     try:
    #         # Extract relevant columns
    #         device = group['device'][0]
    #         timestamps = group['timestamp'].to_numpy()
    #         acc = np.ascontiguousarray(group.select(['ax', 'ay', 'az']).to_numpy())
    #         gyro = np.ascontiguousarray(group.select(['gx', 'gy', 'gz']).to_numpy())
    #         mag = np.ascontiguousarray(group.select(['mx', 'my', 'mz']).to_numpy())
            
    #         # Apply low pass filter
    #         gyro = self._apply_low_pass_filter(gyro)
    #         acc = self._apply_low_pass_filter(acc)
    #         mag = self._apply_low_pass_filter(mag)
    
    #         # Calculate upsampling parameters
    #         upsample_factor = 4  # Increase sampling rate by 4x
    #         n_samples = len(timestamps)
    #         n_upsampled = (n_samples - 1) * upsample_factor + 1
            
    #         # Create upsampled timestamps
    #         t_upsampled = np.linspace(timestamps[0], timestamps[-1], n_upsampled)
            
    #         # Interpolate sensor data
    #         acc_upsampled = np.zeros((n_upsampled, 3))
    #         gyro_upsampled = np.zeros((n_upsampled, 3))
    #         mag_upsampled = np.zeros((n_upsampled, 3))
            
    #         for i in range(3):
    #             acc_upsampled[:, i] = np.interp(t_upsampled, timestamps, acc[:, i])
    #             gyro_upsampled[:, i] = np.interp(t_upsampled, timestamps, gyro[:, i])
    #             mag_upsampled[:, i] = np.interp(t_upsampled, timestamps, mag[:, i])
            
    #         # Transform inputs
    #         gyro_upsampled, acc_upsampled, mag_upsampled = self._transform_inputs(device, gyro_upsampled, acc_upsampled, mag_upsampled)
            
    #         # Estimate orientation at higher sampling rate
    #         qw_up, qx_up, qy_up, qz_up = self.estimation_method(gyro_upsampled, acc_upsampled, mag_upsampled)
            
    #         # Downsample quaternions back to original rate
    #         qw = np.interp(timestamps, t_upsampled, qw_up)
    #         qx = np.interp(timestamps, t_upsampled, qx_up)
    #         qy = np.interp(timestamps, t_upsampled, qy_up)
    #         qz = np.interp(timestamps, t_upsampled, qz_up)
            
    #         # Normalize downsampled quaternions
    #         for i in range(len(timestamps)):
    #             q = np.array([qw[i], qx[i], qy[i], qz[i]])
    #             q = q / np.linalg.norm(q)
    #             qw[i], qx[i], qy[i], qz[i] = q

    #         if 'qw_gt' in group.columns:
    #             # Transform estimated orientation to match ground truth frame
    #             qw_gt = np.ascontiguousarray(group['qw_gt'].to_numpy())
    #             qx_gt = np.ascontiguousarray(group['qx_gt'].to_numpy())
    #             qy_gt = np.ascontiguousarray(group['qy_gt'].to_numpy())
    #             qz_gt = np.ascontiguousarray(group['qz_gt'].to_numpy())
    #             qw, qx, qy, qz = self._transform_orientation(qw, qx, qy, qz, qw_gt, qx_gt, qy_gt, qz_gt)

    #         # Calculate world frame acceleration without gravity
    #         ax_world, ay_world, az_world = self._calculate_world_acceleration(qw, qx, qy, qz, acc)

    #         # Add the estimated quaternions and world frame accelerations to the group
    #         return group.with_columns([
    #             pl.Series('qw', qw),
    #             pl.Series('qx', qx),
    #             pl.Series('qy', qy),
    #             pl.Series('qz', qz),
    #             pl.Series('ax_world_no_gravity', ax_world),
    #             pl.Series('ay_world_no_gravity', ay_world),
    #             pl.Series('az_world_no_gravity', az_world)
    #         ])
    #     except Exception as e:
    #         print(f"Error in _process_group: {e}")
    #         print(f"Group shape: {group.shape}")
    #         print(f"Acc shape: {acc.shape}")
    #         print(f"Gyro shape: {gyro.shape}")
    #         print(f"Mag shape: {mag.shape}")
    #         raise

    def find_calm_frames(self, acc, qw, qx, qy, qz, device, n=500, acc_thresh=0.01, rot_thresh_deg=1.0, fallback=(0,50)):
        from scipy.spatial.transform import Rotation as R
        """
        Finds the calmest interval inside the first n frames using both acceleration and rotation stability.
        If none is found, prints warning and returns [0, 50]
        Returns:
            (start_index, end_index)
        """

        N = min(len(acc), n)
        fallback = (fallback[0], min(fallback[1], N))
        if N < 20:
            print(f"[Device {device}] Too few samples to find calm frames, returning {fallback}")
            return fallback

        # --- compute acceleration magnitude change ---
        acc_mag = np.linalg.norm(acc[:N], axis=1)
        acc_diff = np.abs(np.diff(acc_mag))               # (N-1,)

        # --- compute rotation stability using quaternion difference ---
        q = np.vstack([qw[:N], qx[:N], qy[:N], qz[:N]]).T  # (N,4) wxyz
        rot = R.from_quat(np.column_stack([q[:,1], q[:,2], q[:,3], q[:,0]]))

        # compute angular velocity approx via relative rotation
        ang_vel = np.zeros(N-1)
        for i in range(N-1):
            rel = rot[i].inv() * rot[i+1]
            ang_vel[i] = rel.magnitude() * 180/np.pi      # deg per sample

        # --- calm mask ---
        calm = (acc_diff < acc_thresh) & (ang_vel < rot_thresh_deg)
        calm = np.concatenate([[False], calm])            # shift to align indices

        # --- find longest calm consecutive region ---
        best_len = 0
        best_start = 0
        curr_start = None

        for i in range(N):
            if calm[i]:
                if curr_start is None:
                    curr_start = i
            else:
                if curr_start is not None:
                    length = i - curr_start
                    if length > best_len:
                        best_len = length
                        best_start = curr_start
                    curr_start = None

        # final segment check
        if curr_start is not None:
            length = N - curr_start
            if length > best_len:
                best_len = length
                best_start = curr_start

        # --- results ---
        if best_len < 10:   # too small -> consider no calm region found
            print(f"[Device {device}] No stable calm interval found in first {N} frames. ")
            return fallback

        print(f"[Device {device}] Calm interval: start:{best_start} end:{best_start+best_len} len:{best_len}")
        return best_start, best_start + best_len

    def _process_group(self, group: pl.DataFrame) -> pl.DataFrame:
        try:
            # Extract relevant columns
            device = group['device'][0]
            timestamps = group['timestamp'].to_numpy()
            acc = np.ascontiguousarray(group.select(['ax', 'ay', 'az']).to_numpy()) * self.g
            gyro = np.ascontiguousarray(group.select(['gx', 'gy', 'gz']).to_numpy())
            mag = np.ascontiguousarray(group.select(['mx', 'my', 'mz']).to_numpy())
            
            # Apply low pass filter
            gyro = self._apply_low_pass_filter(gyro)
            acc = self._apply_low_pass_filter(acc)
            mag = self._apply_low_pass_filter(mag)

            if 'qw_gt' in group.columns:
                # Transform estimated orientation to match ground truth frame
                qw_gt = np.ascontiguousarray(group['qw_gt'].to_numpy())
                qx_gt = np.ascontiguousarray(group['qx_gt'].to_numpy())
                qy_gt = np.ascontiguousarray(group['qy_gt'].to_numpy())
                qz_gt = np.ascontiguousarray(group['qz_gt'].to_numpy())

            else:
                raise ValueError("Ground truth quaternions are required for input transformation.")
            
            # transform to get the same format like optitrack rigid bodies
            gyro, acc, mag = self._transform_inputs(device, gyro, acc, mag)


            if self.use_synth_mag:
                print("Using synthetic magnetometer data based on ground-truth orientation.")
                # --- Test: Replace mag with ground-truth rotation-derived mag
                q_gt = np.ascontiguousarray(
                    np.vstack([qw_gt, qx_gt, qy_gt, qz_gt]).T
                )

                # constant magnetic field in world frame
                MAG_WORLD = np.array([1.0, 0.0, 0.0])

                # synthesize magnetometer in sensor frame
                mag = np.zeros_like(acc)
                for i in range(len(q_gt)):
                    # rotate world mag into sensor frame (inverse rotation)
                    mag[i] = VQF.quatRotate(
                        VQF.quatConj(q_gt[i]),
                        MAG_WORLD
                    )


            # Estimate orientation using the selected method
            gyro = np.ascontiguousarray(gyro)
            acc = np.ascontiguousarray(acc)
            mag = np.ascontiguousarray(mag)
            qw, qx, qy, qz = self.estimation_method(gyro, acc, mag)
            
            default=(0,50)
            interval = self.find_calm_frames(acc, qw, qx, qy, qz, device, n=1000, fallback=default)

            # Transform inputs with the first N frames
            qw, qx, qy, qz = self._transform_orientation(qw, qx, qy, qz, qw_gt, qx_gt, qy_gt, qz_gt, interval)

            # Calculate world frame acceleration without gravity
            opt_ax_world, opt_ay_world, opt_az_world = self._calculate_world_acceleration(qw_gt, qx_gt, qy_gt, qz_gt, acc, device, "gt")
            ax_world, ay_world, az_world = self._calculate_world_acceleration(qw, qx, qy, qz, acc, device, "sensor")

            # Add the estimated quaternions and world frame accelerations to the group
            return group.with_columns([
                pl.Series('qw', qw),
                pl.Series('qx', qx),
                pl.Series('qy', qy),
                pl.Series('qz', qz),
                pl.Series('ax_world_no_gravity', ax_world),
                pl.Series('ay_world_no_gravity', ay_world),
                pl.Series('az_world_no_gravity', az_world),
                pl.Series('opt_ax_world_no_gravity', opt_ax_world),
                pl.Series('opt_ay_world_no_gravity', opt_ay_world),
                pl.Series('opt_az_world_no_gravity', opt_az_world)
            ])
        except Exception as e:
            print(f"Error in _process_group: {e}")
            print(f"Group shape: {group.shape}")
            print(f"Acc shape: {acc.shape}")
            print(f"Gyro shape: {gyro.shape}")
            print(f"Mag shape: {mag.shape}")
            raise
        
    def _estimate_vqf(self, gyro: np.ndarray, acc: np.ndarray, mag: np.ndarray) -> tuple:
        try:
             # Configure VQF parameters
            params = {
                'tauAcc': 3.0,          # Time constant for accelerometer fusion
                'motionBiasEstEnabled': True,  # Enable motion bias estimation
                'restBiasEstEnabled': True,    # Enable rest bias estimation
                # 'magDistRejectionEnabled': True, # Enable magnetic disturbance rejection for real mag
                'magDistRejectionEnabled': False, # synthetic mag
            }

            out = offlineVQF(gyro, acc, mag, self.Ts, params=params)
            orientation = out['quat9D'] if self.use_synth_mag else out['quat6D']
            return orientation[:, 0], orientation[:, 1], orientation[:, 2], orientation[:, 3]
        except Exception as e:
            print(f"Error in _estimate_vqf: {e}")
            print(f"Gyro shape: {gyro.shape}")
            print(f"Acc shape: {acc.shape}")
            print(f"Mag shape: {mag.shape}")
            raise
    
    def print_acc_main_direction(self, acc: np.ndarray, device, text=""):
        """
        Prints the dominant gravity axis direction for the FIRST acceleration sample.
        acc shape: (N,3) in [ax, ay, az]
        """

        first = acc[0]               # use first frame only
        axes = ['X', 'Y', 'Z']

        idx = np.argmax(np.abs(first))
        axis = axes[idx]
        sign = '+' if first[idx] > 0 else '-'

        print(f"Device {device} | {text} Gravity: {sign}{axis}")


    def _transform_inputs(self, device, gyro, acc, mag):
        """
        Transforms sensor inputs into the rigid body frame.

        SENSOR AXIS: (when looking on top of the sensor, main arrow pointing up, USB-C port is down)
                X
                |
                |
           Y ---o Z

        RIGID BODY OPTITRACK AXIS: (when looking on top of the sensor, main arrow pointing up)
           X ---o Z
                |
                |
                Y
                
        R_rb_sensor = np.array([
            [0, -1, 0], 
            [1, 0, 0], 
            [0, 0, 1.0]
        ]).T
        """

        mat = R_rb_sensor
            
        gyro = np.dot(gyro, mat.T)
        acc = np.dot(acc, mat.T)
        mag = np.dot(mag, mat.T)

        return gyro, acc, mag


    def _apply_low_pass_filter(self, data):
        nyq = 0.5 * (1 / self.Ts)
        normal_cutoff = self.lp_cutoff / nyq
        b, a = butter(self.filter_order, normal_cutoff, btype='low', analog=False)
        filtered_data = filtfilt(b, a, data, axis=0)
        return filtered_data
    
    def _transform_orientation(self, qw, qx, qy, qz,
                               qw_gt, qx_gt, qy_gt, qz_gt,
                               interval):
        """
        Align VQF ENU orientations with ground-truth world frame using
        VQF's quaternion helpers (normalize, quatConj, quatMultiply).

        q_est : VQF output quaternions (sensor in ENU world), format wxyz
        q_gt  : Ground-truth rigid-body quaternions (in mocap world), wxyz
        """

        try:
            # wxyz
            q_est_all = np.ascontiguousarray(
                np.vstack([qw, qx, qy, qz]).T
            )
            q_gt_all = np.ascontiguousarray(
                np.vstack([qw_gt, qx_gt, qy_gt, qz_gt]).T
            )

            start, end = interval
            end = min(end, len(qw))
            if end <= start:
                raise ValueError("Calm window empty after bounds check")

            q_est_init = q_est_all[start:end].copy()
            q_gt_init = q_gt_all[start:end].copy()

            # normalize each quaternion
            for i in range(q_est_init.shape[0]):
                VQF.normalize(q_est_init[i])
                VQF.normalize(q_gt_init[i])

            # compute alignment quaternions q_align^(k) = q_gt^(k) x (q_est^(k))^{-1} 
            q_align = np.zeros_like(q_est_init)
            for i in range(q_est_init.shape[0]):
                q_est_conj = VQF.quatConj(q_est_init[i])
                q_align[i] = VQF.quatMultiply(q_gt_init[i], q_est_conj)

            # simple normalized average of alignment quaternions 
            # handle antipodal symmetry: flip sign if scalar part negative
            for i in range(q_align.shape[0]):
                if q_align[i, 0] < 0.0:
                    q_align[i] = -q_align[i]

            q_transform = np.mean(q_align, axis=0)
            VQF.normalize(q_transform)

            # apply transformation to all estimated quaternions 
            q_transformed = np.zeros_like(q_est_all)
            for i in range(q_est_all.shape[0]):
                VQF.normalize(q_est_all[i])
                q_transformed[i] = VQF.quatMultiply(q_transform, q_est_all[i])

            # unpack
            qw_new = np.ascontiguousarray(q_transformed[:, 0])
            qx_new = np.ascontiguousarray(q_transformed[:, 1])
            qy_new = np.ascontiguousarray(q_transformed[:, 2])
            qz_new = np.ascontiguousarray(q_transformed[:, 3])

            return qw_new, qx_new, qy_new, qz_new

        except Exception as e:
            print(f"Error in _transform_orientation: {e}")
            raise


    
    def _calculate_world_acceleration(self, qw, qx, qy, qz, acc, device, txt=""):
        try:
            # Prepare quaternions and acceleration vectors
            quats = np.ascontiguousarray(np.array([qw, qx, qy, qz]).T)
            acc_local = np.ascontiguousarray(acc)
            
            # Initialize world frame acceleration array
            acc_world = np.zeros_like(acc_local)
            
            # Rotate each acceleration vector to world frame
            for i in range(len(quats)):
                acc_world[i] = VQF.quatRotate(quats[i], acc_local[i])
            
            self.print_acc_main_direction(acc_world, device, f"After {txt} acc rotation to world frame")
            # Subtract gravity (assuming Z-axis is up in world frame)
            acc_world[:, 2] -= self.g
            
            return acc_world[:, 0], acc_world[:, 1], acc_world[:, 2]
        except Exception as e:
            print(f"Error in _calculate_world_acceleration: {e}")
            raise

    def _estimate_dummy(self, gyro: np.ndarray, acc: np.ndarray, mag: np.ndarray) -> tuple:
        # Dummy estimation method (returns constant quaternion)
        n = len(gyro)
        return np.ones(n), np.zeros(n), np.zeros(n), np.zeros(n)

    def set_estimation_method(self, method: str):
        if method == 'vqf':
            self.estimation_method = self._estimate_vqf
        elif method == 'dummy':
            self.estimation_method = self._estimate_dummy
        else:
            raise ValueError(f"Unknown estimation method: {method}")

    def get_processed_df(self):
        return self.df

    def plot_quaternions(self, output_dir: str = '.'):
        # Group the DataFrame by device
        grouped = self.df.group_by('device')

        # Process each group (device)
        for device, group in grouped:
            self._plot_device_quaternions(device, group, output_dir)

        print(f"Plots saved in {output_dir}")

    def _plot_device_quaternions(self, device, group: pl.DataFrame, output_dir: str):
        # Convert group to pandas for easier plotting
        pd_group = group.to_pandas()

        # Create a new figure with 4 subplots (one for each quaternion component)
        fig, axs = plt.subplots(4, 1, figsize=(12, 16), sharex=True)
        fig.suptitle(f'Quaternion Components for Device {device}')

        # Plot each quaternion component
        components = ['w', 'x', 'y', 'z']
        color = ['red', 'green', 'blue', 'orange']
        for i, component in enumerate(components):
            axs[i].plot(
            pd_group['timestamp'].to_numpy(),
            pd_group[f'q{component}'].to_numpy(),
            alpha=0.5,
            color=color[i],
            label='Estimated'
            )
            # axs[i].plot(
            #     pd_group['timestamp'].to_numpy(),
            #     pd_group[f'q{component}_gt'].to_numpy(),
            #     color=color[i],
            #     linestyle='--',
            #     label='Ground Truth'
            # )
            axs[i].set_ylabel(f'q{component}')
            axs[i].legend()

        # Set the x-label for the bottom subplot
        axs[-1].set_xlabel('Timestamp')

        # Adjust layout and save the figure
        plt.tight_layout()
        # plt.show()
        plt.savefig(f'{output_dir}/quaternions_device_{device}.png')
        plt.close(fig)
    
    def plot_global_acceleration(self, output_dir: str = '.'):
        # Group the DataFrame by device
        grouped = self.df.group_by('device')

        # Process each group (device)
        for device, group in grouped:
            self._plot_device_acceleration(device, group, output_dir)

        print(f"Acceleration plots saved in {output_dir}")

    def _plot_device_acceleration(self, device, group: pl.DataFrame, output_dir: str):
        # Get position trajectory and filter it
        gt_avail = "x_gt" in group
        if gt_avail:
            pos_trajectory = np.array([
                group['x_gt'].to_numpy(), 
                group['y_gt'].to_numpy(), 
                group['z_gt'].to_numpy()
            ]).T
            pos_trajectory = savgol_filter(pos_trajectory, window_length=31, polyorder=2, axis=0, mode="nearest")

            # Get rotation trajectory
            rot_trajectory = np.array([
                group['qx_gt'].to_numpy(), 
                group['qy_gt'].to_numpy(), 
                group['qz_gt'].to_numpy(), 
                group['qw_gt'].to_numpy()
            ]).T

        # Calculate ground truth acceleration
        delta_t = self.Ts
        if gt_avail:
            acc_gt = get_linear_acceleration(pos_trajectory, rot_trajectory, delta_t,
                                        local=False, gravity=[0, 0, 0])
            
            # Apply same filter to ground truth acceleration
            acc_gt = savgol_filter(acc_gt, window_length=31, polyorder=2, axis=0, mode="nearest")

        # Create plots
        fig, axs = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
        fig.suptitle(f'World Frame Acceleration (No Gravity) for Device {device}')

        # Get timestamps
        timestamps = group['timestamp'].to_numpy()

        # Plot each acceleration component
        components = ['x', 'y', 'z']
        for i, component in enumerate(components):
            axs[i].plot(timestamps, 
                    group[f'a{component}_world_no_gravity'].to_numpy(), alpha=0.5, label='Estimated')
            axs[i].plot(timestamps, 
                    group[f'a{component}'].to_numpy(), color="green", alpha=0.5, label='raw')
            
            if gt_avail:
                axs[i].plot(timestamps, 
                        acc_gt[:, i]/9.8, alpha = 0.5,
                        label='Ground Truth')
            axs[i].set_ylabel(f'Acceleration {component} (g)')
            axs[i].legend()

        # Set the x-label for the bottom subplot
        axs[-1].set_xlabel('Timestamp')

        # Adjust layout and save/show the figure
        plt.tight_layout()
        # plt.show()
        plt.savefig(f'{output_dir}/acceleration_device_{device}.png')
        plt.close(fig)

    def _apply_second_pass_correction(self, group: pl.DataFrame, apply_rotation: bool = False, n_init_samples: int = 300) -> pl.DataFrame:
        try:    
            # Extract acceleration data
            est_acc = np.ascontiguousarray(np.array([
                group['ax_world_no_gravity'].to_numpy(),
                group['ay_world_no_gravity'].to_numpy(),
                group['az_world_no_gravity'].to_numpy()
            ]).T)

            est_acc_opt = np.ascontiguousarray(np.array([
                group['opt_ax_world_no_gravity'].to_numpy(),
                group['opt_ay_world_no_gravity'].to_numpy(),
                group['opt_az_world_no_gravity'].to_numpy()
            ]).T)

            # Extract quaternion data
            est_quat = np.ascontiguousarray(np.array([
                group['qw'].to_numpy(),
                group['qx'].to_numpy(),
                group['qy'].to_numpy(),
                group['qz'].to_numpy()
            ]).T)

            # Extract ground truth quaternions
            gt_quat = np.ascontiguousarray(np.array([
                group['qw_gt'].to_numpy(),
                group['qx_gt'].to_numpy(),
                group['qy_gt'].to_numpy(),
                group['qz_gt'].to_numpy()
            ]).T)

            # Calculate ground truth acceleration
            pos_trajectory = np.ascontiguousarray(np.array([
                group['x_gt'].to_numpy(),
                group['y_gt'].to_numpy(),
                group['z_gt'].to_numpy()
            ]).T)
            pos_trajectory = savgol_filter(pos_trajectory, window_length=10, polyorder=2, axis=0, mode="nearest")

            acc_gt = get_linear_acceleration(pos_trajectory, gt_quat, self.Ts,
                                        local=False, gravity=[0, 0, 0])
            acc_gt = savgol_filter(acc_gt, window_length=10, polyorder=2, axis=0, mode="nearest")
            acc_gt = (acc_gt / 9.81) if self.g == 1.0 else acc_gt  # Convert to g
            acc_gt = np.ascontiguousarray(acc_gt)

            # Find points where ground truth acceleration is close to zero
            zero_threshold = 0.1 * self.g
            zero_mask = np.all(np.abs(acc_gt) < zero_threshold, axis=1)
            
            if np.sum(zero_mask) > 0:
                # Calculate bias at zero-acceleration points
                bias = np.mean(est_acc[zero_mask], axis=0)
                bias_opt = np.mean(est_acc_opt[zero_mask], axis=0)
                print(f"\nDevice {group['device'][0]} acceleration bias:")
                print(f"X: {bias[0]:.3f}ms^2")
                print(f"Y: {bias[1]:.3f}ms^2")
                print(f"Z: {bias[2]:.3f}ms^2")
                print(f"Found {np.sum(zero_mask)} zero-acceleration points")
                
                # Apply bias correction
                est_acc = est_acc - bias
                est_acc_opt = est_acc_opt - bias_opt
            else:
                print(f"\nDevice {group['device'][0]}: No zero-acceleration points found with threshold {zero_threshold}g")

            # Calculate error after bias correction
            acc_error_after_bias = np.mean(np.linalg.norm(est_acc - acc_gt, axis=1))
            quat_error_current = np.mean(np.abs(1 - np.sum(est_quat * gt_quat, axis=1)**2))

            print(f"\nDevice {group['device'][0]} errors after bias correction:")
            print(f"Acceleration error: {acc_error_after_bias:.3f}ms^2")
            print(f"Quaternion error: {quat_error_current:.3f}")

            if not apply_rotation:
                # Return results with only bias correction
                return group.with_columns([
                    pl.Series('ax_world_no_gravity', est_acc[:, 0]),
                    pl.Series('ay_world_no_gravity', est_acc[:, 1]),
                    pl.Series('az_world_no_gravity', est_acc[:, 2]),
                    pl.Series('opt_ax_world_no_gravity', est_acc_opt[:, 0]),
                    pl.Series('opt_ay_world_no_gravity', est_acc_opt[:, 1]),
                    pl.Series('opt_az_world_no_gravity', est_acc_opt[:, 2])
                ])

            # Proceed with rotation correction if requested
            print("\nApplying rotation correction using first", n_init_samples, "samples...")
            
            # Ensure we don't try to use more samples than we have
            n_init_samples = min(n_init_samples, len(est_quat))
            
            # Create rotation object from initial quaternions
            r_est = Rotation.from_quat(est_quat[:, [1,2,3,0]])  # Convert to scipy convention (x,y,z,w)
            r_gt = Rotation.from_quat(gt_quat[:, [1,2,3,0]])

            # Find optimal rotation that minimizes quaternion error for initial samples
            def objective(params):
                # Create rotation from parameters
                r_correction = Rotation.from_rotvec(params)
                
                # Apply correction to estimated rotation (only for initial samples)
                r_corrected = r_correction * r_est[:n_init_samples]
                
                # Convert back to quaternions (w,x,y,z)
                q_corrected = np.column_stack([r_corrected.as_quat()[:, 3], 
                                            r_corrected.as_quat()[:, 0:3]])
                
                # Calculate quaternion error for initial samples
                quat_error = np.mean(np.abs(1 - np.sum(q_corrected * gt_quat[:n_init_samples], axis=1)**2))
                
                return quat_error

            # Optimize to find best correction
            from scipy.optimize import minimize
            result = minimize(objective, np.zeros(3), method='Nelder-Mead')
            
            if not result.success:
                print("Warning: Optimization did not converge")
                return group

            # Apply optimal correction
            r_correction = Rotation.from_rotvec(result.x)

            print(f"Calculated correction matrix:\n{r_correction.as_matrix()}")
            
            # Convert to quaternion (w,x,y,z format)
            correction_quat = np.array([r_correction.as_quat()[3],
                                    r_correction.as_quat()[0],
                                    r_correction.as_quat()[1],
                                    r_correction.as_quat()[2]])

            # Apply correction to all quaternions
            q_corrected = np.zeros_like(est_quat)
            for i in range(len(est_quat)):
                q_corrected[i] = VQF.quatMultiply(correction_quat, est_quat[i])
                
            # Apply correction to all acceleration data
            acc_corrected = r_correction.apply(est_acc)
            acc_opt_corrected = r_correction.apply(est_acc_opt)

            # Calculate final errors (over entire trace)
            acc_error_after = np.mean(np.linalg.norm(acc_corrected - acc_gt, axis=1))
            quat_error_after = np.mean(np.abs(1 - np.sum(q_corrected * gt_quat, axis=1)**2))

            # Calculate errors for initial segment
            acc_error_init = np.mean(np.linalg.norm(acc_corrected[:n_init_samples] - acc_gt[:n_init_samples], axis=1))
            quat_error_init = np.mean(np.abs(1 - np.sum(q_corrected[:n_init_samples] * gt_quat[:n_init_samples], axis=1)**2))

            print(f"\nDevice {group['device'][0]} final errors:")
            print(f"Initial {n_init_samples} samples:")
            print(f"  Acceleration error: {acc_error_init:.3f}g")
            print(f"  Quaternion error: {quat_error_init:.3f}")
            print(f"Full trace:")
            print(f"  Acceleration error: {acc_error_after:.3f}g (vs {acc_error_after_bias:.3f}g after bias only)")
            print(f"  Quaternion error: {quat_error_after:.3f} (vs {quat_error_current:.3f} after bias only)")

            # Return results with both corrections
            return group.with_columns([
                pl.Series('qw', q_corrected[:, 0]),
                pl.Series('qx', q_corrected[:, 1]),
                pl.Series('qy', q_corrected[:, 2]),
                pl.Series('qz', q_corrected[:, 3]),
                pl.Series('ax_world_no_gravity', acc_corrected[:, 0]),
                pl.Series('ay_world_no_gravity', acc_corrected[:, 1]),
                pl.Series('az_world_no_gravity', acc_corrected[:, 2]),
                pl.Series('opt_ax_world_no_gravity', acc_opt_corrected[:, 0]),
                pl.Series('opt_ay_world_no_gravity', acc_opt_corrected[:, 1]),
                pl.Series('opt_az_world_no_gravity', acc_opt_corrected[:, 2]),
            ])

        except Exception as e:
            print(f"Error in _apply_second_pass_correction: {e}")
            print(f"Group shape: {group.shape}")
            print(f"Est acc shape: {est_acc.shape}")
            print(f"GT acc shape: {acc_gt.shape}")
            raise
                
# Example usage:
# df = pl.read_csv('/home/ws/rosbags/rosbag2_2024_10_02-15_32_22/processed_imu.csv')
# estimator = OrientationEstimator(df)
# estimator.estimate_orientation()
# processed_df = estimator.get_processed_df()
# print(processed_df)
# estimator.plot_quaternions('output_plots')
 