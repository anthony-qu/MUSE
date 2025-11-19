#!/usr/bin/env bash
# run before
# conda create -n test python==3.9
# conda activate test

pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.4.0
echo "torch installed"
pip install numpy
echo "numpy installed"

pip install torch-scatter==2.1.2+pt24cu121 -f https://pytorch-geometric.com/whl/torch-2.4.0+cu121.html --no-cache-dir
pip install torch-sparse==0.6.18 -f https://pytorch-geometric.com/whl/torch-2.4.0+cu121.html --no-cache-dir
pip install torch-cluster==1.6.3 -f https://pytorch-geometric.com/whl/torch-2.4.0+cu121.html --no-cache-dir
pip install torch-spline-conv==1.2.2 -f https://pytorch-geometric.com/whl/torch-2.4.0+cu121.html --no-cache-dir
pip install torch-geometric==2.6.1 -f https://pytorch-geometric.com/whl/torch-2.4.0+cu121.html --no-cache-dir
echo "torch sub installed"

pip install scanpy
echo "scanpy installed"
pip install ipdb
pip install annoy
pip install timm
pip install ipykernel
python -m ipykernel install --name test --user


# install iSTAR
pip install -r iSTAR_dependencies.txt --upgrade-strategy only-if-needed 
echo "iSTAR installed"

# test this: 
# installing iSTAR pytorch-lightning upgrade torch to 2.6.0, now force
# reinstall of torch 2.4.0 to try
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.4.0


# printout
python - <<'PY'
import torch, sys, numpy, pkgutil
print("Python:", sys.version.split()[0])
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("NumPy:", numpy.__version__)
print("Installed packages (subset):",
      [p.name for p in pkgutil.iter_modules() if p.name in
       ("torch", "torchvision", "torch_geometric", "scanpy", "numpy")])
PY