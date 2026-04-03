# PNP

Code for SIGGRAPH 2024 [paper]() "Physical Non-inertial Poser (PNP): Modeling Non-inertial Effects in Sparse-inertial Human Motion Capture". See [Project Page](https://xinyu-yi.github.io/PNP/).

# How to run
First follow the setup mentioned on github to get started (https://xinyu-yi.github.io/PNP/).
Some changes were made to the original PNP code avilable on github, as the preprocessing and test files are not compatible.
This includes hardcoding to use DIP's SMPL pose for TotalCapture (see `process.py`)

## Preprocessing
For preprocessing (and not using download-ready datasets) download all listed datasets of `process.py` and change the path if necessary. In-line/Comment the datasets that are needed in __main __.

If done like me (having `/PNP` in `/src/experimental/PNP` with the datasets in `/data` to not copy datasets multiple times, execute `python src/experimental/PNP/process.py` from the root/workspace). 

### Evaluation
As there are some dependencies and hardcoded paths from the author of PNP, I recommend changing directory into `/PNP` and then executing `python test.py` to have a smoother experience. 

With this approach, you have to copy the result of the preprocessed data found in `/data` into `/PNP/data`. See the loads in the __main __ of `test.py`.



