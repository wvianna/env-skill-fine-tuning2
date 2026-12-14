#!/bin/bash
# slurm/finetuning_2gpu.slurm
# Fine-tuning BERTimbau + LoRA em 2 GPUs NVIDIA A2 com DDP (torchrun)
# Submissão (da raiz de hpc-finetuning-bert/):
#   sbatch slurm/finetuning_2gpu.slurm
# Fallback se a GPU estiver indisponível: slurm/finetuning_cpu.slurm

#SBATCH --job-name=bertimbau-lora-2gpu
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

#SBATCH --gres=gpu:2

#SBATCH --time=01:30:00
#SBATCH --mem=64G

set -Eeuo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?execute a partir da raiz do projeto hpc-finetuning-bert}"
cd "${PROJECT_ROOT}"
mkdir -p results models

echo "=================================="
echo "Fine-tuning BERTimbau com LoRA - 2 GPUs A2 (DDP)"
echo "=================================="
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Nó: $(hostname)"
echo "Data início: $(date -Is)"
echo "Diretório: ${PROJECT_ROOT}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-não definida}"
echo ""

if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo "ERRO: nvidia-smi não encontrado no nó GPU." >&2
    exit 1
fi
echo ""

if ! command -v spack &> /dev/null; then
    # shellcheck disable=SC1091
    source /opt/software/spack/share/spack/setup-env.sh
fi
spack env activate --dir "${PROJECT_ROOT}"
echo "Spack: $(spack --version)"
echo ""

if [ ! -f ".venv/bin/activate" ]; then
    echo "ERRO: Venv não encontrado em .venv/bin/activate" >&2
    echo "Execute scripts/prepare_environment.sh no nó de login (após A2/A3)." >&2
    exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# Nós de cálculo não têm internet: usar o cache HF pré-carregado no login (NFS /home)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
# Carregar o modelo do diretório local do snapshot (evita has_file() via rede)
HF_SNAPSHOT_DIR="$(find "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--neuralmind--bert-base-portuguese-cased/snapshots" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -n 1)"
if [ -n "${HF_SNAPSHOT_DIR}" ]; then
    export BERTIMBAU_MODEL_PATH="${HF_SNAPSHOT_DIR}"
    echo "Modelo local: ${BERTIMBAU_MODEL_PATH}"
else
    echo "ERRO: snapshot local do BERTimbau não encontrado no cache HF. Execute scripts/prepare_environment.sh no login." >&2
    exit 1
fi

# Verifica PyTorch e exige 2 GPUs visíveis neste job
python - <<'EOF'
import sys
import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA disponível: {torch.cuda.is_available()}")
if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    print("ERRO: são necessárias 2 GPUs visíveis neste job. Use 1 GPU ou a partição cpu.", file=sys.stderr)
    sys.exit(1)
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")
print(f"Versão CUDA do PyTorch: {torch.version.cuda}")
EOF
echo ""

export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"

echo "--- Iniciando treinamento distribuído (DDP, 2 GPUs) ---"
torchrun --standalone --nproc_per_node=2 src/train_ddp.py

echo ""
echo "--- Executando avaliação ---"
python src/evaluate.py

echo ""
echo "=================================="
echo "Job DDP concluído em $(date -Is)"
echo "=================================="