export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 CUDA_DEVICE_ORDER=PCI_BUS_ID XFORMERS_DISABLED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ -d /mnt/data/kaigeliang/hiad_course_20261117/.venv ]]; then
  base=/mnt/data/kaigeliang/hiad_course_20261117
  export PYTHONPATH="/mnt/data/kaigeliang/strong_baselines_20261118/vendor:$base/extra_site:$base/compat_site"
  py="$base/.venv/bin/python"
else
  py="$HOME/venvs/aiaa3201-p1p2/bin/python"
fi
