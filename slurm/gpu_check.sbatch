#!/bin/bash
#SBATCH --job-name=rag-gpucheck
#SBATCH --partition=gpu-l40,gpu-rtx6000,gpu-a40,gpu-gtx1080
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=logs/gpu_check_%j.out
# Vérifie tôt que torch (build CUDA 13.2) tourne avec le driver des nœuds GPU (risque pour l'étape 6).
hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cd /nfs/scratch/ctluong/rag-qdrant
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
