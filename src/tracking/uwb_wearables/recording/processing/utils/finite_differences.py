from scipy.spatial.transform import Rotation as R
import numpy as np
from numpy.linalg import norm
from scipy import signal

#TODO: implement nonuniform fd 
# https://pdf.sciencedirectassets.com/271589/1-s2.0-S0307904X00X00157/1-s2.0-0307904X94000207/main.pdf?X-Amz-Security-Token=IQoJb3JpZ2luX2VjEIH%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJGMEQCIGxfEZLfK4FqZmizLPteRNKk3ruDnCoj%2BuKzNZv%2BGAnQAiAvejtzYugyCWKfRb3n3rOI3g8eq7yggcbCRoZdtrgO%2Fiq7BQi6%2F%2F%2F%2F%2F%2F%2F%2F%2F%2F8BEAUaDDA1OTAwMzU0Njg2NSIM7TyEvsGiDlI9JXv%2BKo8FaPlc7CjQhCO7vAYqk2AIGhEe3pxPDN5GrQFq%2Fxj5jLOPRcarx6S4p2CkDh6XjxM8NQjSIQelQurRoErmEjSvs6TsbLRaYOOa2xkQ9TWlh0v8qqq4W8%2FwxA95HnyW4PUyo7Y6VYcoSJ%2FNofZ6pnStaIexRhg4NvA19pWoCaYuIQAhgT7D7U1xxkM5s9uK0s3QkOyZUqU3s2ISZ9DyLb2FShG7QJFpnGa6IsplpRT3x7Q4OhbRFsE8cSL%2BJAF4wLp3%2BNGlSMb1umRtAFp8v%2Be6gXymYmhX7Jd602DJ4AVcZ%2FkJBHNW4AAPCQg36xm3B5HjqLATy0WCDnyHNRSbV6XD%2B%2F5rDCY9OFdhvtDpPzQbISKtO3fieKPT9FnX36EF5Hhfj%2F%2FgvraStH79Y9hsgHRWNFTU6CQ6tkpioOgVrab3xuqsb96MaAGoKnFVQahCZaddvs7Q6p0cCrKUUaEm4dvFKE%2FeTSTvD5ZFF2n2f%2FLzms7l8fDPPFEgzvPR1jjaYskdbNSWo03U4FqGrUlKjX70DFrRgdtWozV387oukrlo2YS2%2FnxO7%2FIcwfaIcYmrYUlO6uqq%2BZ5XbvPOJTXrO0MnM6Ak199msFVcCj31naSJ62KCASNa4YyMIEjJhlxMNym0GbAllOUo1xNJDS%2F2AoPWgZ1E9%2Fj6Z4b0vgIx32Zww9%2FKRGN5P%2BzpLgJQRZ4xPiAJMAgCNl408%2FiDmHEtg4V8BbWWGOh0lWs%2FU7%2BMmpO%2Fz8y%2FiEk6hfSS2rG7ktveUjgBUC7CadIWxYXlySX7thB09hVJSdtFWY7iFSNi8qNEkeFk3ICnBUG5U20W%2FFy4FRNjDbV8E%2BXjsvy9zSstmolH7cxKahrkbigVkopUYKUIpTD9vOGjBjqyAelRVfOXOYjJjUnMzgT0TplkK0WqXga%2BFjDSj%2F%2BL4LT%2FzzpF9Z%2BZ7uLraTRAJ56q1SQ4XgkRZhKP4RrR8qLQmOhjdnklZVJ5w24IrO1g2zqklRpXGR8wKZ%2BnKl%2FM5zL5ri%2FIXWYODlKn8wU1bou%2Fb3Uw%2B8tS3JqvGRFG3GFL3AbDQenAw2V22IoDa321O4fpQVjA9WstW91pZNxtf775AoQUIo31NHeZJsqZnDhOnz1uOSY%3D&X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Date=20230601T101131Z&X-Amz-SignedHeaders=host&X-Amz-Expires=300&X-Amz-Credential=ASIAQ3PHCVTYXNPLSI36%2F20230601%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Signature=fdf869ad0e8177ae652ea39bf2bd381acd1de5f8032f68399a317fad7b8e29ff&hash=d4f1ac6cc8cc832a6c071d65481607883f3a401bf29587e776842ea940d8197b&host=68042c943591013ac2b2430a89b270f6af2c76d8dfd086a07176afe7c76c2c61&pii=0307904X94000207&tid=spdf-88d114a8-db43-4011-87d7-a9db070c1be8&sid=49b6b6271a72e046f52a219183e4db65ce04gxrqb&type=client&tsoh=d3d3LnNjaWVuY2VkaXJlY3QuY29t&ua=050b590356520e015b&rr=7d06ac445b5e18cf&cc=ch


# class quaternion():
#     '''
#     used for non-normalized quaternion calculation
#     hamiltanion: [w, x, y, z]
#     '''
#     def __init__(self, quat, hamiltonian=True) -> None:
#         if type(quat) != list:
#             quat = quat.tolist()
#         if not hamiltonian:
#             quat = quat[-1:] + quat[:-1]
#         self.w = quat[0]
#         self.x = quat[1]
#         self.y = quat[2]
#         self.z = quat[3]
    
#     def __mul__(self, other):
#         if type(other) == quaternion:
#             w = self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z
#             x = self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y
#             y = self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x
#             z = self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w
#         elif type(other) in (int, float):
#             w = self.w * other
#             x = self.x * other
#             y = self.y * other
#             z = self.z * other
#         return quaternion([w,x,y,z])
    
#     def to_list(self, hamiltonian=True):
#         if hamiltonian:
#             l = [self.w, self.x, self.y, self.z]
#         else:
#             l = [self.x, self.y, self.z, self.w]
#         return l

#     def inv(self):
#         return quaternion([self.w, -self.x, -self.y, -self.z])

def first_derivative(f, h, order=2):
    '''
    finite difference approximation of the first derivative 
        using central difference
    input:
        f: data array
        h: step size
        order: order of accuracy
    output: array of the same size as f
    '''
    n = len(f)
    df = np.zeros(n)

    if order == 2:
        for i in range(1, n-1):
            df[i] = (1/h) * (- 1/2*f[i-1] + 1/2*f[i+1])
            df[0] = df[1]
            df[-1] = df[-2]

    # TODO: pad the zero values at the beginning and the end
    elif order == 4:
        for i in range(2, n-2):
            df[i] = (1/h) * (- 1/12*f[i+2] + 2/3*f[i+1] 
                                - 2/3*f[i-1] + 1/12*f[i-2])
        df[:2] = df[2]
        df[-2:] = df[-3]

    elif order == 6:
        for i in range(3, n-3):
            df[i] = (1/h) * (1/60*f[i+3] - 3/20*f[i+2] + 3/4*f[i+1]
                               - 3/4*f[i-1] + 3/20*f[i-2] - 1/60*f[i-3])
        df[:3] = df[3]
        df[-3:] = df[-4]

    elif order == 8:
        for i in range(4, n-4):
            df[i] = (1/h) * (- 1/280*f[i+4] + 4/105*f[i+3] - 1/5*f[i+2] + 4/5*f[i+1]
                               - 4/5*f[i-1] + 1/5*f[i-2] - 4/105*f[i-3] + 1/280*f[i-4])
        df[:4] = df[4]
        df[-4:] = df[-5]
    else:
        print('invalid order of accuracy')
    
    return df

def second_derivative(f, h, order=2):
    '''
    finite difference approximation of the second derivative 
        using central difference
    parameters:
        f (1d array): input data
        h: step size
        order: order of accuracy
    output: array of the same size as f
    '''
    n = len(f)
    d2f = np.zeros(n)

    if order == 2:
        for i in range(1, n-1): 
            d2f[i] = 1/(h ** 2) * (f[i+1] - 2*f[i] + f[i-1])
        # extrapolate to edges

    elif order == 4:
        for i in range(2, n-2):
            d2f[i] = (1/(h**2)) * (-1/12*f[i+2] + 4/3*f[i+1] - 5/2*f[i] 
                                + 4/3*f[i-1] - 1/12*f[i-2])
        # TODO: extrapolate to edges 

    elif order == 6:
        for i in range(3, n-3):
            d2f[i] = (1/(h**2)) * (1/90*f[i+3] - 3/20*f[i+2] + 3/2*f[i+1] - 49/18*f[i] 
                               + 3/2*f[i-1] - 3/20*f[i-2] + 1/90*f[i-3])
            
    elif order == 8:
        for i in range(4, n-4):
            d2f[i] = (1/(h**2)) * (-1/560*f[i+4] + 8/315*f[i+3] - 1/5*f[i+2] + 8/5*f[i+1] - 205/72*f[i] 
                               + 8/5*f[i-1] - 1/5*f[i-2] + 8/315*f[i-3] - 1/560*f[i-4])
        d2f[:4] = d2f[4]
        d2f[-4:] = d2f[-5]
    else:
        print('invalid order of accuracy')
    
    return d2f

def get_derivative(f, h, der_order=int, acc_order=4):
    '''
    parameters:
        f (nd array): input data
        h (float or 1d array): step size
        der_order: order of derivative
        acc_order: order of accuracy
    output: 
        array of the same size as f
    '''
    # process the step size
    if type(h) != float:
        h = np.mean(h)

    if der_order == 1:
        func = first_derivative
    elif der_order == 2:
        func = second_derivative

    if len(np.shape(f)) == 1:   # 1d array input
        df = func(f, h, acc_order)
    else:
        n = np.shape(f)[1]
        df = np.array([func(f[:, i], h, acc_order) for i in range(n)]).T
    return df
        
def get_linear_acceleration(pos_trajectory, rot_trajectory, delta_t, 
                            local=False, gravity=[0,0,0], rotation=None, filtering=False):
    '''
    get the global/local acceleration by performing double differentiation on the position trajectory
    and add gravity
    input: 
        pos_trajectory: nx3 array of floats, global position 
        rot_trajectory: nx1 list of scipy rotation objects or nx4 list of quaternions
        delta_t: float, time step between samples
        local: binary, whether the output should be in local frame or global frame
        gravity: 3x1 array
        rotation: calibration angle from bone to imu frame
    output: 
        3-axis acceleration, nx3
    '''
    if type(pos_trajectory) == list:
        pos_trajectory = np.array(pos_trajectory)
    n_frames = np.shape(pos_trajectory)[0]

    acc = get_derivative(pos_trajectory, delta_t, 2, 8)

    # add gravity
    acc += gravity

    # tranfrom from global to local
    if local:
        for i in range(n_frames):
            if type(rot_trajectory) == list:
                r = rot_trajectory[i].inv()
            else:
                r = R.from_quat(rot_trajectory[i,:]).inv()
            acc[i, :] = r.apply(acc[i, :])

    # rotate frame to bone 
    if rotation is not None:
        for i in range(n_frames):
            acc[i, :] = rotation.apply(acc[i, :])

    if filtering:
        b, a = signal.butter(8, 0.2, btype='low')  
        acc = signal.filtfilt(b, a, acc, axis=0)

    return acc

def get_rotational_velocity(rot_trajectory, delta_t, local=True, hamiltonian=False, 
                         rotation=None, filtering=True):
    '''
    local omega = 2 conjugate(theta) x dtheta
    input: 
        rot_trajectory: nx1 list of scipy rotation objects or nx4 list of quaternions
        delta_t: float, time step between samples
        local: binary, whether the output should be in local frame or global frame
        hamiltonian: whether the input quaternion uses the hamiltonian convention
        rotation: calibration angle from bone to imu frame
    output: 
        3-axis local/global rotational velocity, nx3
    '''
    omega = []
    n_frames = len(rot_trajectory)
    if type(rot_trajectory) != np.ndarray:
        quat = np.array([r.as_quat() for r in rot_trajectory])   # nx4
    else:
        quat = rot_trajectory
    dquat = get_derivative(quat, delta_t, 1, 8)

    for i in range(n_frames): 
        dq = quaternion(dquat[i, :], hamiltonian)
        q_conj = quaternion(quat[i, :], hamiltonian).inv()
        if local:
            w = q_conj * dq * 2
        else:   # global
            w = dq * q_conj * 2
        omega.append(w.to_list()[1:])   # remove the scalar component

    omega = np.array(omega).reshape(-1, 3)
    # rotate frame 
    if rotation is not None:
        for i in range(n_frames):
            omega[i, :] = rotation.apply(omega[i, :])
        
    if filtering:
        b, a = signal.butter(8, 0.4, btype='low')  
        omega = signal.filtfilt(b, a, omega, axis=0)

    return omega

# ignore these
def get_rotational_acceleration(rot_trajectory, delta_t, local=True, hamiltonian=False, smoothing=False):

    alpha = []
    n_frames = len(rot_trajectory)
    if type(rot_trajectory) != np.ndarray:
        quat = np.array([r.as_quat() for r in rot_trajectory])   # nx4
    else:
        quat = rot_trajectory
    dquat = get_derivative(quat, delta_t, 2, 8)

    for i in range(n_frames): 
        dq = quaternion(dquat[i, :], hamiltonian)
        q_conj = quaternion(quat[i, :], hamiltonian).inv()
        if local:
            w = q_conj * dq * 2
        else:   # global
            w = dq * q_conj * 2
        alpha.append(w.to_list()[1:])   # remove the scalar component

    alpha = -np.array(alpha).reshape(-1, 3)

    if smoothing:
        b, a = signal.butter(8, 0.1, btype='low')  
        # b = firwin(10, 0.2)
        # a = 1
        alpha = signal.filtfilt(b, a, alpha, axis=0)
    return alpha

def local_linear_accleration(mocap, joint_name, gravity=[0,0,0], rotation=None):
    '''
    calculate the local acceleration from the kinematic chain
    '''
    acc = []
    root = mocap.root
    filtered_rot = root.smooth_rotation()
    filtered_pos = root.smooth_position()
    root_acc = get_linear_acceleration(filtered_pos, filtered_rot, 
                                          mocap.frame_time, local=False)
    # root_acc = get_linear_acceleration(root.pos_trajectory, root.rot_trajectory, 
    #                                       mocap.frame_time, local=False)
    acc = root_acc
    
    if joint_name != root.name:
        parents = mocap.get_joint_parents(joint_name)
        # iterate through the kinematic chain
        while len(parents) > 1:
            p = parents.pop()
            c = parents[-1]
            print(p,c)
            # filtered_rot = p.rot_trajectory
            filtered_rot = p.smooth_rotation()
            omega = get_rotational_velocity(filtered_rot, mocap.frame_time, local=False, hamiltonian=False, smoothing=True)
            alpha = get_rotational_acceleration(filtered_rot, mocap.frame_time, local=False, hamiltonian=False, smoothing=True)
            for i in range(mocap.frame_number):
                r = R.from_quat(filtered_rot[i,:])
                o = r.apply(c.offset)
                # o = c.offset
                # equation 12 from IMUSim
                # acc[i, :] += r.apply(np.cross(alpha[i, :], o) + np.dot(o, omega[i, :])*omega[i, :] 
                #                - (norm(omega[i]))**2*o)
                # equation from robot dynamics 2.122
                acc[i, :] += np.cross(alpha[i, :], o) + np.cross(omega[i, :], np.cross(omega[i, :], o))
    
    acc += gravity 
    
    # from global to local
    j = mocap.get_joint(joint_name)  # the joint of interest
    filtered_rot = j.smooth_rotation()
    for i in range(mocap.frame_number):
        r = R.from_quat(filtered_rot[i, :]).inv()
        acc[i, :] = r.apply(acc[i, :])

    # rotate frame from bone to imu
    if rotation is not None:
        for i in range(mocap.frame_number):
            acc[i, :] = rotation.apply(acc[i, :])

    return acc
