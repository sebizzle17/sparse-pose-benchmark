FROM ubuntu:18.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && \
    apt-get install -y \
        build-essential pkg-config git \
        python3.7 python3.7-dev python3-pip \
        libsuitesparse-dev libblas-dev liblapack-dev gfortran && \
    rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.7 1

RUN python -m pip install --upgrade pip && \
    python -m pip install \
        torch \
        chumpy \
        vctoolkit \
        open3d \
        pybullet \
        qpsolvers 

ENV CFLAGS="-I/usr/include/suitesparse"

RUN python -m pip install cvxopt

# Install dependencies
RUN apt-get update && apt-get install -y \
    wget curl build-essential libssl-dev unzip

# Install CMake >= 3.16 (here: 3.25.2)
RUN curl -L https://github.com/Kitware/CMake/releases/download/v3.25.2/cmake-3.25.2-linux-aarch64.tar.gz \
  | tar --strip-components=1 -xz -C /usr/local


# More installs
RUN python -m pip install cvxopt

RUN apt-get update && apt-get install -y libeigen3-dev

RUN apt install -y python3-numpy python3-scipy python3-matplotlib

RUN pip install cython

RUN apt install -y cmake-curses-gui

RUN apt-get update && apt-get install -y libboost-all-dev

# Eval script of PIP needs this
RUN pip install qpsolvers[quadprog]

# For OpenGL
RUN apt-get update && apt-get install -y libgl1

COPY ./src/experimental/Catch2 /workspace/src/experimental/Catch2
COPY ./src/experimental/rbdl /workspace/src/experimental/rbdl
COPY ./src/experimental/pip /workspace/src/experimental/pip
COPY data/processed /workspace/data/processed
COPY data/PIP /workspace/data/PIP
COPY data/smplx_models /workspace/data/smplx_models

# make Catch2 for RBDL
WORKDIR /workspace/src/experimental/Catch2
RUN cmake -Bbuild -H. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CXX_FLAGS="-O2" && \
    cmake --build build/ --target install

# Copy RBDL Python bindings
RUN cp /workspace/src/experimental/rbdl/rbdl-build/python/rbdl*.so /usr/local/lib/python3.7/dist-packages/

# (if needed): Package for PNP paper
RUN python -m pip install \
        numpy-quaternion

WORKDIR /workspace

### Install once
# git clone https://github.com/catchorg/Catch2.git
# git clone --recursive https://github.com/rbdl/rbdl


# If needed: update compiler
# RUN add-apt-repository ppa:ubuntu-toolchain-r/test && \
#     apt-get update && \
#     apt-get install -y gcc-10 g++-10 && \
#     update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-10 100 && \
#     update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-10 100


### Do this every time when docker is rebuilt:
# cd /workspace/src/experimental/Catch2
# cmake -Bbuild -H. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CXX_FLAGS="-O2"
# cmake --build build/ --target install
# cp /workspace/src/experimental/rbdl/python/rbdl*.so /usr/local/lib/python3.7/dist-packages/
# cd /workspace/src/experimental/pip

### Rebuild RBDL for python; needs to be done for every environment
# $ENV/bin/cmake --build build --target install
# cp ../rbdl/rbdl-build/python/rbdl*.so $(python - <<EOF
# import site; print(site.getsitepackages()[0])
# EOF)
# cd ../pip
### Test Implementation
# python - <<'EOF'
# import sys, site, subprocess
# print("Python:", sys.executable)
# print("Site-packages:", site.getsitepackages())
# print("CMake:", subprocess.check_output(["cmake", "--version"]).decode().splitlines()[0])
# import rbdl; print("rbdl OK:", rbdl.__file__)
# EOF


### Install RBDL with docker
# cd /workspace/src/experimental/rbdl
# mkdir rbdl-build
# cd rbdl-build
# cmake -D CMAKE_BUILD_TYPE=Release ..
# make -j$(nproc)
# ccmake ..
# (turn on RBDL_BUILD_URDFREADER, RBDL_BUILD_ADDON_PYTHON_WRAPPER, and tests if wanted)
# (press c and g if errors are resolved)
### (A small fix of rbdl-python_api.h is needed on this version)
### open /rbdl/rbdl-build/python/rbdl-python_api.h and att at the top: #include <rbdl/rbdl.h>
# cd /workspace/src/experimental/rbdl
# make -j$(nproc)
# cd /workspace/src/experimental/rbdl/rbdl-build/python
# python setup.py install
# PYTHONPATH=/workspace/src/experimental/rbdl/rbdl-build/python
### Maybe needs `python setup.py build_ext --inplace` in /rbdl-build/python 


### Third time's the charm
micromamba install ccmake

/usr/bin/cmake ..   -DCMAKE_BUILD_TYPE=Release   -DRBDL_BUILD_ADDON_PYTHON_WRAPPER=ON   -DRBDL_BUILD_URDFREADER=ON

ccmake ..

make -j$(nproc)

cd /rbdl/rbdl-build/python
pip install -e .