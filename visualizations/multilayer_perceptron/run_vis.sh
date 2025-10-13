#!/bin/bash

# Activate the correct conda environment
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate mlp_env


# Navigate to project folder (optional if already there)
cd ~/Documents/my-git-project/scns/visualizations/multilayer_perceptron

# Run the visualization
python render3.py

conda activate mlp_env
conda install -c conda-forge vtk=9.1.0 mayavi=4.8.1 pyqt


