## Install torch without CCL

```bash
pip uninstall -y torch
git clone https://github.com/pytorch/pytorch
cd pytorch
git submodule sync ; git submodule update --init --recursive

pip install --group dev
pip install mkl-static mkl-include
make triton

rm -rf build
python tools/amd_build/build_amd.py
env \
  USE_NCCL=0 \
  USE_RCCL=0 \
  USE_C10D_NCCL=0 \
  CMAKE_DISABLE_FIND_PACKAGE_rccl=ON \
  CMAKE_POLICY_VERSION_MINIMUM=3.5 \
  python -m pip install --no-build-isolation -v -e . 2>&1 | tee log

```