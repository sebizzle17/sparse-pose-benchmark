import pickle, numpy as np
from config import paths

with open(paths.smpl_pkl_file_raw, 'rb') as f:
    print(f"Opening {paths.smpl_pkl_file_raw}")
    data = pickle.load(f, encoding='latin1')

# Convert sparse matrices
if not isinstance(data['J_regressor'], np.ndarray):
    data['J_regressor'] = data['J_regressor'].toarray()

with open(paths.smpl_pkl_file, 'wb') as f:
    pickle.dump(data, f, protocol=2)