# Be in /shubold, assuming /shubold/t-bt-... exists

# Get micromamba
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
export PATH=$HOME/bin:$PATH
source ~/.bashrc
micromamba --version
micromamba shell init -s bash
source ~/.bashrc

# Create your environment
micromamba create -n pip-env -c conda-forge python=3.7 \
    pip cmake git gxx_linux-64 gcc_linux-64 make \
    suitesparse blas lapack eigen boost \
    numpy scipy matplotlib cython \
    libgl -y

# Activate it
micromamba activate pip-env

# Installing 
pip install --upgrade pip
pip install torch chumpy vctoolkit open3d pybullet qpsolvers cvxopt
pip install qpsolvers[quadprog] numpy-quaternion

micromamba install -n pip-env -c conda-forge cmake
micromamba install -n pip-env -c conda-forge catch2

# Build RBDL (basic version, extend if addons are needed)
cd t-bt-2025-benchmarkingSparseInert/src/experimental
git clone --recursive https://github.com/rbdl/rbdl.git
cd rbdl
mkdir -p rbdl-build
cd rbdl-build
ccmake ..
# make -j$(nproc)

# cd python

# Copy Python bindings from rbdl
# cp *.so $(python -c "import site; print(site.getsitepackages()[0])")
