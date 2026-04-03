# PIP-ENV Installation
My successful installation of pip-env on a linux server with Python 3.7 using micromamba.

First: Try it the normal way.
`micromamba create -n pip-env python=3.7 -f pip_env.yml`

This failed for me in the python pip part, so I did the following:
`conda activate pip-env`

Install pyqt5, x11 (for glcontext) with conda
```
micromamba install -c conda-forge pyqt=5 sip=4

micromamba install -c conda-forge   xorg-libx11   xorg-libxau   xorg-libxdmcp   xorg-libxext   xorg-libxrender   xorg-libxfixes   xorg-libxcb   xorg-xorgproto
```

Remove any old pip versions of pyqt5, sip, glcontext
`pip uninstall -y PyQt5 PyQt5-sip sip glcontext`

Install glcontext
`pip install glcontext --no-build-isolation --no-deps`

Install all the pip packages of the env file (with `--no-deps` and without Qt-related things); look in the env file for the up-to-date version.
```
pip install --no-deps \
ConfigArgParse==1.7.1 \
Flask==2.2.5 \
GitPython==3.1.45 \
Jinja2==3.1.6 \
MarkupSafe==2.1.5 \
Pillow==9.5.0 \
PyOpenGL==3.1.10 \
PyQt5-stubs==5.15.6.0 \
PyYAML==6.0.1 \
Pygments==2.17.2 \
Werkzeug==2.2.3 \
addict==2.4.0 \
aitviewer==1.13.0 \
attrs==24.2.0 \
backcall==0.2.0 \
charset-normalizer==3.4.3 \
chumpy==0.70 \
click==8.1.8 \
comm==0.1.4 \
cvxopt==1.3.2 \
dash==2.15.0 \
dash-core-components==2.0.0 \
dash-html-components==2.0.0 \
dash-table==5.0.0 \
decorator==5.1.1 \
docker-pycreds==0.4.0 \
fastjsonschema==2.21.2 \
fvcore==0.1.5.post20221221 \
gitdb==4.0.12 \
glfw==2.10.0 \
h5py==3.8.0 \
idna==3.10 \
imageio==2.31.2 \
imgui==2.0.0 \
importlib-metadata==6.7.0 \
importlib-resources==5.12.0 \
iopath==0.1.10 \
ipython==7.34.0 \
ipywidgets==8.1.7 \
itsdangerous==2.1.2 \
jedi==0.19.2 \
joblib==1.3.2 \
jsonschema==4.17.3 \
jupyter_core==4.12.0 \
jupyterlab_widgets==3.0.15 \
matplotlib-inline==0.1.6 \
nbformat==5.7.0 \
nest-asyncio==1.6.0 \
numpy-quaternion==2023.0.4 \
open3d==0.17.0 \
opencv-python==4.12.0.88 \
packaging==24.0 \
pandas==1.3.5 \
parso==0.8.5 \
pexpect==4.9.0 \
pickleshare==0.7.5 \
pkgutil_resolve_name==1.3.10 \
platformdirs==4.0.0 \
plotly==5.18.0 \
portalocker==2.7.0 \
prompt_toolkit==3.0.48 \
protobuf==4.24.4 \
psutil==7.1.0 \
ptyprocess==0.7.0 \
pybullet==3.2.7 \
pyquaternion==0.9.9 \
pyrsistent==0.19.3 \
pytz==2025.2 \
qpsolvers==4.4.0 \
quadprog==0.1.11 \
requests==2.31.0 \
retrying==1.4.2 \
scikit-learn==1.0.2 \
sentry-sdk==2.40.0 \
setproctitle==1.3.3 \
smmap==5.0.2 \
smplx==0.1.28 \
tabulate==0.9.0 \
tenacity==8.2.3 \
termcolor==2.3.0 \
threadpoolctl==3.1.0 \
tqdm==4.67.1 \
traitlets==5.9.0 \
transforms3d==0.4.2 \
trimesh==3.23.5 \
urllib3==2.0.7 \
vctoolkit==0.1.16.0 \
wandb==0.18.7 \
wcwidth==0.2.14 \
widgetsnbextension==4.0.14 \
yacs==0.1.8 \
zipp==3.15.0
```