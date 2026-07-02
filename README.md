# Fourier Imitation Learning

This is an open-source project that aims to provide a set of imitation learning algorithms and environments.


# Installation

To begin, clone this repository locally
```bash
git clone --recursive git@github.com:balazsgyenes/fourier-il.git
```

Create a conda/mamba environment with **Python 3.10**:
```bash
mamba create -p ./.env python=3.10
mamba activate ./.env
```

## Torch

Install [pytorch](https://pytorch.org/get-started/locally/)>=2.7, torchvision and [torch geometric](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).
We use torch 2.8.0 simply because torch_cluster and torch_scatter often do not have pre-built binaries for the newest torch versions.

```bash
pip3 install torch==2.8 torchvision torch_geometric
```

Install the additional libraries for torch geometric for your specific torch and cuda version according to [the instructions](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html#additional-libraries):

```bash
python -c "import torch; print(torch.__version__)"
# >>> 2.8.0+cu128

TORCH_PLUS_CUDA=$(python -c "import torch; print(torch.__version__)")
pip install torch_cluster torch_scatter -f https://data.pyg.org/whl/torch-${TORCH_PLUS_CUDA}.html
```

### Building torch_cluster and torch_scatter from source

If pip cannot find a precompiled binary of torch_cluster and torch_scatter for your specific pytorch+cuda versions, you must compile them from source.
Install the CUDA toolkit version that matches the CUDA version of your installed pytorch. You can check the version like this:

```bash
python -c "import torch; print(torch.version.cuda)"
```

After installing CUDA toolkit, don't forget to add the cuda/bin folder to your path according to the [post-installation actions](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#mandatory-actions)!
Then run the following commands according to [the instructions from torch geometric](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html#installation-from-source):

```bash
export PATH=/usr/local/cuda/bin:$PATH
export CPATH=/usr/local/cuda/include:$CPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export DYLD_LIBRARY_PATH=/usr/local/cuda/lib:$DYLD_LIBRARY_PATH

pip install --no-binary :all: --no-cache-dir --no-build-isolation --verbose torch_cluster torch_scatter
```

The `--no-build-isolation` flag was necessary for me, but may not be necessary for you depending on your platform.

## Python dependencies

Install the remaining requirements:

```bash
pip install -r requirements.txt
```

Don't forget to log in to wandb, especially if you are setting up on a cluster or new platform!
```bash
wandb login
```

Depending on your use case, there may also be additional pip requirements to install:

### Real Robot

The real robot requires some additional hardware drivers and opencv.

```bash
pip install -r requirements_robot.txt
```

Also don't forget to install the pyzed using the following command:

```bash
python /usr/local/zed/get_python_api.py
```

### Testing

Some testing code and mockups require pytest or other packages.

```bash
pip install -r requirements_test.txt
```

## RoboCasa

Warning: RoboCasa downgrades gymnasium to 0.26.2 numpy to 1.23.3.
Therefore it is not recommended to install RoboCasa in the same conda environment as Novometis, FoundationStereo, or any other environment suite.

```bash
pip install git+https://github.com/ARISE-Initiative/robosuite@9bbd9c44b23191fda94de6538afc568eb5a4b285
pip install -e third_party/robocasa
pip install numpy==1.23.3 moviepy

python third_party/robocasa/robocasa/scripts/download_kitchen_assets.py
```

Overview of [Atomic(Single-Stage)](https://robocasa.ai/docs/tasks_scenes_assets/atomic_tasks.html) and [Composite(Multi-Stage) Tasks](https://robocasa.ai/docs/tasks_scenes_assets/composite_tasks.html).

[Download your desired dataset]((https://robocasa.ai/docs/use_cases/downloading_datasets.html)) based on the type of demonstrations: 

```bash
python -m robocasa.scripts.download_datasets --ds_types human_raw
```

(Optionally) If you want to include other observation modalities (e.g., depth) or use different observation resolution, you need to re-render already existing demos. Please check environments/simulation/robocasa/scripts/data_states_to_obs.py for all command-line options.

```bash
python environments/simulation/robocasa/scripts/data_states_to_obs.py --dataset ${ABSOLUTE_PATH_TO_HDF5_DEMO_FILE} --output_name ${NAME_RE_RENDERED_HDF5_DEMO_FILE} --camera_height 224 --camera_width 224  
```

## ManiSkill

Warning: Maniskill downgrades gymnasium to 0.29.1 and numpy to 1.26.4.
Therefore it is not recommended to install ManiSkill in the same conda environment as Novometis, FoundationStereo, or any other environment suite.

Install ManiSkill with:
```bash
# sapien requires the deprecated pkg_resources module, which requires setuptools<81
pip install -U "setuptools<81" mani_skill
pip install -U gymnasium  # reinstall modern Gymnasium
```

Optionally, define a directory for maniskill downloads
```bash
export MS_ASSET_DIR=path/to/where/to/save/all/mani_skill_data
```

Download your desired dataset. [Overview of Tasks](https://maniskill.readthedocs.io/en/latest/user_guide/datasets/demos.html)
```bash
python -m mani_skill.utils.download_demo ${ENV_ID}
```

(Optionally) If you intend to render obs in 256x256, please go into your mani_skill.trajectory.replay_trajectory and add following code to line 522:
```python
env_kwargs["sensor_configs"] = {
        "base_camera": {"width": 256, "height": 256},
        "hand_camera": {"width": 256, "height": 256},  # comment out if necessary
    }
```

Replay the data. Edit flags if necessary.
```bash
python -m mani_skill.trajectory.replay_trajectory \
    --traj-path demos/${ENV_ID}/motionplanning/trajectory.h5 \
    --target-control-mode pd_ee_delta_pose \
    -o rgbd \
    --num-envs 25 \
    --save-traj \
    # --count 150 \
    # --sim-backend physx_cuda \
    # --use_env_states # necessary if using physx_cuda
```

(Optionally) Preprocess the goal embeddings for every task.
Be aware, embeddings might differ each time they're preprocessed! If possible, just use the provided ones.
```bash
python -m scripts.maniskill_preprocess_goals
```

(Optionally) Add preprocessed embeddings to dataset
```bash
python -m scripts.maniskill_add_goals_to_h5 \
    --filepath /path/to/.h5 \
    --env-id ${ENV_ID}
```

Split the generated .h5 file into single .h5's for each trajectory.
```bash
python -m scripts.maniskill_split_trajectories.py \
    --input /path/to/task.h5 \
    --output /path/to/data_dir
```

(Optionally) Create a folder for MultiTask Training
```bash
python3 -m scripts.maniskill_combine_datasets \
    -o group2 \
    -d PegInsertionSide-v1 PlugCharger-v1 StackCube-v1 \
    -n 450
```

# Data

By default, the training data should be located in a subfolder called `datasets`. However, this can be modified by creating a local override config. For example, create a file at `configs/local/default.yaml`, and add the following:

```yaml
# @package _global_

# path to data directory
paths:
  data_dir: ${oc.env:HOME}/datasets/3d-sim2real
  preprocessed_dir: ${oc.env:HOME}/preprocessed_data
  debug_preprocessed_dir: ${oc.env:HOME}/.cache/debug_preprocessed_data
```

# Useful Commands

## Training

Start training model MODEL on dataset DATA, for experiment EXP (optional), on platform PLAT (optional):

```bash
python train.py data=DATA obs_encoder=MODEL experiment=EXP platform=PLAT
```

Start training without logging to wandb and without saving model checkpoints:

```bash
python train.py debug="[no_wandb,no_model_checkpoints]"
```

## Testing

Test a trained model (from local log_dir PATH) by computing MSE against held-out demonstration data:

```bash
python test.py --config-name=test_on_dataset checkpoint.log_dir=PATH
```

Test a trained model (from wandb run with id ID) on a RoboCasa environment: 
```bash 
python test.py --config-name=test_robocasa checkpoint.wandb_run_id=ID
```

Test a pair of trained models on real robot:

```bash
python test_pair.py
```

## Misc

Visualize dataset DATA (optional), after applying transforms for experiment EXP. You must also choose whether to render RGB images with render_cameras or pointcloud with render_pointcloud. Simultaneously rendering both is not possible.

```bash
# to render images:
python predict.py --config-name=visualize_dataset data=DATA
# to render point clouds:
python predict.py --config-name=visualize_dataset data=DATA obs_modality=robocasa_pointclouds +transforms@data.gpu_batch_transforms.t90_render_pcd: render_pointcloud
```

Visualize observations produced by vision pipeline for experiment EXP on real robot:

```bash
python predict.py --config-name=visualize_real_robot
```

# Acknowledgements

The code of this repository is based on the [Fast-MaIL framework](https://github.com/xiaogangjia/fast_mail) of Xiaogang Jia.
