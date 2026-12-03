#!/usr/bin/env bash
#SBATCH --job-name=mlp-gpu-smoke
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.log

source ./scripts/slurm/common.sh
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python - <<'PY'
import torch

print(f"PyTorch {torch.__version__}, CUDA runtime {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

x = torch.ones((32, 32), device="cuda", requires_grad=True)
y = x @ x
y.sum().backward()
torch.cuda.synchronize()
torch.testing.assert_close(y, torch.full_like(y, 32))
torch.testing.assert_close(x.grad, torch.full_like(x, 64))
print("CUDA matrix multiplication and backpropagation passed.")
PY
python -m pytest -q -m cuda
