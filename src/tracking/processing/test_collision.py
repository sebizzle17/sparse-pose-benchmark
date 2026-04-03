import smplx
from coap import attach_coap
import torch
import time 
import pyrender
import numpy as np
import trimesh
import os
from tqdm import tqdm
# from config import SMPL_JOINT_IDX_MAPPING,bvh_map
import re
import pickle

def timer(fn):
    from time import perf_counter
    
    def inner(*args, **kwargs):
        start_time = perf_counter()
        to_execute = fn(*args, **kwargs)
        end_time = perf_counter()
        execution_time = end_time - start_time
        print('{0} took {1:.8f}s to execute'.format(fn.__name__, execution_time))
        return to_execute
    
    return inner

class UWB_collision:
    def __init__(self,smpl_model_path: str,vi_mask=None,ji_mask=None,visualize=False,device="cpu") -> None:
        model = smplx.create(smpl_model_path)
        self.device = device
        self.model = attach_coap(model).to(self.device)
        self.vi_mask = vi_mask
        self.ji_mask = ji_mask
        self.visulize = visualize
        
        if visualize:
            self.viewer = pyrender.Viewer(
                            pyrender.Scene(ambient_light=[0.02, 0.02, 0.02], bg_color=[1.0, 1.0, 1.0]), 
                            use_raymond_lighting=True, run_in_thread=True, viewport_size=(1920, 1080))
        
    
    def batch_compute_UWB_collision(self,body_pose: torch.tensor,global_orient: torch.tensor, transl = None, betas = None, use_v_mask=True,get_uwb=False):
        CHUNK_SIZE = 1
        batch_size = body_pose.size(0)
        res_loss = torch.zeros(batch_size,6,6)
        if get_uwb:
            uwb_syn = torch.zeros(batch_size,6,6)
        
        pose_chunks = torch.split(body_pose,CHUNK_SIZE)
        glb_pose_chunks = torch.split(global_orient,CHUNK_SIZE)
        trasnl_chunks = None if transl is None else torch.split(transl,CHUNK_SIZE)
        betas_chunks = None if betas is None else torch.split(betas,CHUNK_SIZE)
        for chunk_idx in tqdm(range(len(pose_chunks))):
            input_dict = {
                "body_pose":pose_chunks[chunk_idx],
                "global_orient":glb_pose_chunks[chunk_idx],
                "transl": trasnl_chunks[chunk_idx] if trasnl_chunks else None,
                "betas": betas_chunks[0] if betas_chunks else None,
                "use_v_mask": use_v_mask
            }
            loss,sensor_pos = self.compute_UWB_collision(**input_dict)
            res_loss[chunk_idx*CHUNK_SIZE:(chunk_idx+1)*CHUNK_SIZE] = loss
            if get_uwb:
                uwb_syn[chunk_idx*CHUNK_SIZE:(chunk_idx+1)*CHUNK_SIZE] = torch.cdist(sensor_pos,sensor_pos).view(-1,6,6)
                
        if get_uwb:
            return res_loss,uwb_syn
        
        return res_loss
  
    def compute_UWB_collision(self,body_pose: torch.tensor,global_orient: torch.tensor, transl = None, betas = None, use_v_mask=True):
        """
        Args:
            body_pose (torch.tensor): (B, 23 * 3)
            global_orient (torch.tensor): (B, 1 * 3)
        """
        smpl_output =  self.model(body_pose=body_pose.to(self.device),
                                    global_orient=global_orient.to(self.device),
                                    transl = None if transl is None else transl.to(self.device),
                                    betas = None if betas is None else betas.to(self.device),
                                    return_verts=True,
                                    return_full_pose=True)
        
        if use_v_mask:
            UWB_sensor_pos = smpl_output.vertices[:,self.vi_mask,:] 
        else:
            UWB_sensor_pos = smpl_output.joints[:,self.ji_mask,:] 
        
        return self.compute_collision_loss(UWB_sensor_pos, smpl_output),UWB_sensor_pos
    

    def compute_collision_loss(self, sensor_pos: torch.tensor, smpl_output, collision_percent=True):
        """
        Args:
            sensor_pos (torch.tensor): (B, vert/joint_num, 3)

        Returns:
            collision_loss_matrix: (b,v,v) 
        """
        batch,v_num,dim = sensor_pos.size()
        collision_loss_matrix = torch.zeros(batch,v_num,v_num)
        resolution = 0.01
        # rays = [(sensor_pos[:,i],sensor_pos[:,j],(i,j)) for i in range(v_num-1) for j in range(i+1, v_num)]
        # steps = max([(torch.linalg.norm(start-end,dim=-1)/resolution).to(torch.int) for start,end,_ in rays])
        # Q = [start * (1-lb) + end * lb for start,end,_ in rays for lb in torch.linspace(0,1,steps=steps.item())]
       
        for i in range(v_num-1):
            for j in range(i+1,v_num):
                start = sensor_pos[:,i]
                end = sensor_pos[:,j]
                num_step = torch.max((torch.linalg.norm(start-end,dim=-1)/resolution).to(torch.int))# reso
                num_steps = max(1, num_step.item())
                Q = [start * (1-lb) + end * lb for lb in torch.linspace(0,1,steps=num_steps)]
                
                query_samples = torch.stack(Q).transpose(0,1)
                collision_loss,collision_mask = self.model.coap.collision_loss(query_samples.to(self.device),smpl_output)
                
                if self.visulize:
                    #print(f"collision loss between vert{i} and vert{j}",collision_loss.item())
                    print(f"collision percent between vert{i} and vert{j}",(torch.sum(collision_mask,dim=-1)/collision_mask.size(-1)).item())
                    q_p = query_samples.view(-1,3)
                    self.visualize(self.model,smpl_output,query_samples=q_p,collision_samples=q_p[collision_mask.view(-1)])
                    print('waiting 5 seconds')
                    input()
                    
                collision_loss_matrix[:,i,j]=torch.sum(collision_mask,dim=-1)/collision_mask.size(-1) if collision_percent else collision_loss
                collision_loss_matrix[:,j,i]=torch.sum(collision_mask,dim=-1)/collision_mask.size(-1) if collision_percent else collision_loss
          
        return collision_loss_matrix
    
    @torch.no_grad()
    def visualize(self, model=None, smpl_output=None, scene_mesh=None, query_samples=None, collision_samples=None):

        def vis_create_pc(pts, color=(0.0, 1.0, 0.0), radius=0.005):
            if torch.is_tensor(pts):
                pts = pts.cpu().numpy()

            tfs = np.tile(np.eye(4), (pts.shape[0], 1, 1))
            tfs[:, :3, 3] = pts
            sm_in = trimesh.creation.uv_sphere(radius=radius)
            sm_in.visual.vertex_colors = color

            return pyrender.Mesh.from_trimesh(sm_in, poses=tfs)

        self.viewer.render_lock.acquire()
        # clear scene
        while len(self.viewer.scene.mesh_nodes) > 0:
            self.viewer.scene.mesh_nodes.pop()

        if smpl_output is not None:
            # posed_mesh = model.coap.extract_mesh(smpl_output, use_mise=True)[0]
            # posed_mesh = trimesh.Trimesh(vertices=posed_mesh.vertices, faces=posed_mesh.faces)
            posed_mesh = trimesh.Trimesh(smpl_output.vertices[0].detach().cpu().numpy(), model.faces)
            mesh = pyrender.Mesh.from_trimesh(posed_mesh)

            self.viewer.scene.add(mesh)

        #VIEWER.scene.add(pyrender.Mesh.from_trimesh(scene_mesh))
        if query_samples is not None:
            self.viewer.scene.add(vis_create_pc(query_samples, color=(0.0, 1.0, 0.0)))
        if collision_samples is not None:
            self.viewer.scene.add(vis_create_pc(collision_samples, color=(1.0, 0.0, 0.0)))

        self.viewer.render_lock.release()




def main_amass(amass_dir):
    UWB_C = UWB_collision(smpl_model_path='data_old/SMPL_NEUTRAL.pkl',
                            vi_mask=torch.tensor([1961, 5424, 1176, 4662, 457, 3021]),
                            ji_mask=torch.tensor([18, 19, 4, 5, 15, 0]),
                            visualize=False,device="cuda")
    keys = ["pose", "tran"]
    raw_data = {
                k:torch.load(os.path.join("data_old/test_split",f"{k}.pt"))   
                        for k in keys
                }
    collision_loss = []
    for seq_id in tqdm(range(len(raw_data["pose"]))):
        pose = raw_data["pose"][seq_id]
        transl = raw_data["tran"][seq_id]
        # breakpoint()

        c_loss = UWB_C.batch_compute_UWB_collision(body_pose=pose[:,1:].view(-1,69),
                                                     global_orient=pose[:,:1].view(-1,3),
                                                     transl=transl.view(-1,3))

        collision_loss.append(c_loss)
        
    torch.save(collision_loss, os.path.join(amass_dir, 'uwb_collision.pt'))

def main_dip(dip_dir,split="train"):
    UWB_C = UWB_collision(smpl_model_path='data/SMPL_NEUTRAL.pkl',
                            vi_mask=torch.tensor([1961, 5424, 1176, 4662, 411, 3021]),
                            ji_mask=torch.tensor([18, 19, 4, 5, 15, 0]),
                            visualize=True,device="cuda")
    print("Load raw data from ",os.path.join(dip_dir,f"{split}.pt"))
    raw_data = torch.load(os.path.join(dip_dir,f"{split}.pt"))
    
    collision_loss = []
    for seq_id in tqdm(range(len(raw_data["pose"]))):
        pose = raw_data["pose"][seq_id]
        transl = raw_data["tran"][seq_id]
        c_loss = UWB_C.batch_compute_UWB_collision(body_pose=pose[:,3:].view(-1,69),
                                                     global_orient=pose[:,:3].view(-1,3),
                                                     transl=transl.view(-1,3))
        collision_loss.append(c_loss)
        
    torch.save(collision_loss, os.path.join(dip_dir, f'{split}_uwb_collision.pt'))
    
@torch.no_grad() 
def main_amass_TIP(parent_dir = "/home/chqian/Project/TIP/transformer-inertial-poser/data/A_ver"):
    tage = "v1"
    pose_file = os.path.join(parent_dir, f"pose_train_{tage}.npy")

    pose_info = np.load(pose_file) #n,54
    N_frame = pose_info.shape[0]
    print("Pose shape:",pose_info.shape)
    pose_info = pose_info.reshape((N_frame,18,3)) #exclude wrists,hands,teos
    smpl_pose = torch.zeros(N_frame, 24, 3)

    non_root_active_idx = list(range(-1,19))
    non_root_active_idx.remove(14);non_root_active_idx.remove(18) #remove l/r wrist
    map_nimble_to_smpl = [SMPL_JOINT_IDX_MAPPING[bvh_map[idx]] for idx in non_root_active_idx]

    smpl_pose[:,map_nimble_to_smpl,:] = torch.from_numpy(pose_info).float()
    
    smpl_pose = smpl_pose.view(-1,72)
    
    UWB_C = UWB_collision(smpl_model_path='data/SMPL_NEUTRAL.pkl',
                            vi_mask=torch.tensor([1961, 5424, 1176, 4662, 411, 3021]),
                            ji_mask=torch.tensor([18, 19, 4, 5, 15, 0]),
                            visualize=False,device="cuda")
    
    c_loss,uwb_syn = UWB_C.batch_compute_UWB_collision(body_pose=smpl_pose[:,3:].view(-1,69),
                                                    global_orient=smpl_pose[:,:3].view(-1,3),
                                                    get_uwb=True,use_v_mask=False)

    np.save(os.path.join(parent_dir, f"uwb_col_train_{tage}.npy"), c_loss.detach().cpu().numpy())
    np.save(os.path.join(parent_dir, f"uwb_train_{tage}.npy"), uwb_syn.detach().cpu().numpy())


@torch.no_grad() 
def main_dip_tc_TIP(parent_dir = "/home/chqian/Project/TIP/transformer-inertial-poser/data/A_ver",
                    name_contains = ["dipimu_s_09","dipimu_s_10","tcimu","DanceDB"],
                    imu_readings_dirs=["preprocessed_DIP_IMU_v0", "preprocessed_TotalCapture_v0"],flush_cached=True):
    
    tage = "v1"
    imu_readings_dirs = [dataset_name.replace("v0",tage) for dataset_name in imu_readings_dirs]

    def get_all_testing_filenames(name_contains_list):
        file_paths = []
        parent_dir
        for src_dir in imu_readings_dirs:
            src_dir = os.path.join(parent_dir, src_dir)
            with os.scandir(src_dir) as it:
                for entry in it:
                    n = entry.name
                    if n.endswith('pkl'):
                        f_path = os.path.join(src_dir, n)
                        for name_contains in name_contains_list:
                            if re.search(name_contains, f_path, re.IGNORECASE):
                                file_paths.append(f_path)

                                break
                            # break to here
        return file_paths
    
    test_files = get_all_testing_filenames(name_contains)
    for f in test_files:
        if not (os.path.exists(f)):
            print("ignored ", f)
            continue
        
        with open(f, "rb") as handle:
            data = pickle.load(handle)

        if "uwb" in data and not flush_cached:
            print("Existing uwb",f)
            continue
        
        pose_info = data["nimble_qdq"][:, 3:57]
        
        N_frame = pose_info.shape[0]
        pose_info = pose_info.reshape((N_frame,18,3)) #exclude wrists,hands,teos
        smpl_pose = torch.zeros(N_frame, 24, 3)

        non_root_active_idx = list(range(-1,19))
        non_root_active_idx.remove(14);non_root_active_idx.remove(18) #remove l/r wrist
        map_nimble_to_smpl = [SMPL_JOINT_IDX_MAPPING[bvh_map[idx]] for idx in non_root_active_idx]

        smpl_pose[:,map_nimble_to_smpl,:] = torch.from_numpy(pose_info).float()
        
        smpl_pose = smpl_pose.view(-1,72)
        
        UWB_C = UWB_collision(smpl_model_path='data/SMPL_NEUTRAL.pkl',
                                vi_mask=torch.tensor([1961, 5424, 1176, 4662, 411, 3021]),
                                ji_mask=torch.tensor([18, 19, 4, 5, 15, 0]),
                                visualize=False,device="cuda")
        
        c_loss,uwb_syn = UWB_C.batch_compute_UWB_collision(body_pose=smpl_pose[:,3:].view(-1,69),
                                                        global_orient=smpl_pose[:,:3].view(-1,3),
                                                        get_uwb=True,use_v_mask=False)

        data.update({"uwb": uwb_syn.detach().cpu().numpy(), "uwb_c": c_loss.detach().cpu().numpy()})
        with open(f, "wb") as handle_save:
            pickle.dump(data,
                        handle_save,
                        protocol=pickle.HIGHEST_PROTOCOL)
            
        print('file save at file:',f)

    # np.save(os.path.join(parent_dir, f"uwb_col_train_{tage}.npy"), c_loss.detach().cpu().numpy())
    # np.save(os.path.join(parent_dir, f"uwb_train_{tage}.npy"), uwb_syn.detach().cpu().numpy())

if __name__ == "__main__":
    #main_dip(paths.dipimu_dir,split="test")
    main_amass("data/AMASS_syn/test_split")
    #main_amass(add_uwb=True,test_split=True)
    # uwb_c = UWB_collision(smpl_model_path='/home/chqian/Project/COAP/smpl/SMPL_python_v.1.1.0/smpl/SMPL_NEUTRAL.pkl',
    #                         vi_mask=torch.tensor([1961, 5424, 1176, 4662, 411, 3021]),
    #                         ji_mask=torch.tensor([18, 19, 4, 5, 15, 0]),
    #                         visualize=True)
    # for _ in range(100):
    #     uwb_c.compute_UWB_collision(body_pose=torch.zeros(1,69),global_orient=torch.ones(1,3))
    #main_amass_TIP(parent_dir="/local/home/chqian/Transformer-Inertial-Poser/data")
    # main_dip_tc_TIP(parent_dir="/local/home/chqian/Transformer-Inertial-Poser/data/A_ver",
    #                 imu_readings_dirs=["preprocessed_DIP_IMU_v0", "preprocessed_TotalCapture_v0","syn_DanceDB_v0"])