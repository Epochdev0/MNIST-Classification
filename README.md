# 🧠 Neural Network MNIST

This is a local copy of the [SCNS](https://github.com/Annjnk/scns) project, configured to run smoothly on **Apple Silicon (M1/M2)** Macs.

It visualizes and experiments with a multilayer perceptron (MLP) neural network on the MNIST dataset using **Mayavi** for 3D graphics.

---

## ⚙️ Environment Setup (macOS M1/M2)

### 🧰 Requirements
- **Python 3.9+**
- **Miniconda** or **Anaconda**
- Tested on **macOS (Apple Silicon)**

Main libraries used:
- `mayavi==4.8.1`
- `vtk==9.1.0`
- `pyqt5`
- `numpy`, `matplotlib`, etc.

---

### 1. Install Miniconda (if not installed)
Download from:  
👉 [https://docs.conda.io/en/latest/miniconda.html](https://docs.conda.io/en/latest/miniconda.html)

---

### 2. Clone the Repository

```bash
git clone https://github.com/Annjnk/Neural-network-project.git
cd Neural-network-project/scns/visualizations/multilayer_perceptron
```

### 3. Create and Activate the Conda Environment
```bash
conda env create -f environment.yml
conda activate mlp_env
```
### 4. Run the Visualization Script
```bash
python render3.py
```
### 🧩 Troubleshooting
EnvironmentFileNotFound	You’re not in the folder with environment.yml	
cd Neural-network-project/scns/visualizations/multilayer_perceptron
python: can't open file 'render3.py'	
Wrong directory	Run cd into the correct folder
Mayavi/VTK errors	Missing 3D visualization dependencies	
Try reinstalling Mayavi: conda install mayavi -c conda-forge

### 🧠 Notes
Works best with Python 3.9
Requires an environment with VTK, PyQt5, and Mayavi
The project focuses on neural network visualization, not just training accuracy
Recommended to run in a Conda environment on macOS M1/M2
