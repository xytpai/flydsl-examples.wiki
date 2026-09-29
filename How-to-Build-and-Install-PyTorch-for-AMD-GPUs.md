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

## Meet errors?

```bash
ls -l /usr/lib/x86_64-linux-gnu/libhsa-runtime64.so* /opt/rocm/lib/libhsa-runtime64.so*
sudo apt remove -y libhsa-runtime64-1   # distro HSA, not ROCm's
cd /home/yuxu/pytorch/build
ninja
cd /home/yuxu/pytorch
pip install -e . --no-build-isolation

# for rccl missing error
apt-get update ; apt-get install --reinstall -y rccl
```
