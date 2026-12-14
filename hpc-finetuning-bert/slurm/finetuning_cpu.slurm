#!/bin/bash
# slurm/finetuning_cpu.slurm
# Fallback em CPU: fine-tuning BERTimbau + LoRA na partição cpu
# Use quando a GPU estiver indisponível (partição gpu sem GPU livre/driver) ou para
# validar o pipeline nos nós CPU (bartolomeu-dias, vasco-da-gama).
# Submissão (da raiz de hpc-finetuning-bert/):
#   sbatch slurm/finetuning_cpu.slurm

#SBATCH --job-name=bertimbau-lora-cpu
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16

#SBATCH --time=02:00:00
#SBATCH --mem=32G

set -Eeuo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?execute a partir da raiz do projeto hpc-finetuning-bert}"
cd "${PROJECT_ROOT}"
mkdir -p results models

echo "=================================="
echo "Fine-tuning BERTimbau com LoRA - CPU (fallback)"
echo "=================================="
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "Nó: $(hostname)"
echo "Data início: $(date -Is)"
echo "Diretório: ${PROJECT_ROOT}"
echo "CPUs alocadas: ${SLURM_CPUS_PER_TASK:-N/A}"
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

# Limita threads ao que o Slurm alocou para evitar oversubscription
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"

python - <<'EOF'
import torch

print(f"PyTorch: {torch.__version__}")
print(f"CUDA disponível: {torch.cuda.is_available()} (esperado False no nó CPU)")
print(f"Threads PyTorch: {torch.get_num_threads()}")
EOF
echo ""

echo "--- Iniciando treinamento em CPU ---"
python src/train.py

echo ""
echo "--- Executando avaliação ---"
python src/evaluate.py

echo ""
echo "=================================="
echo "Job CPU concluído em $(date -Is)"
echo "=================================="
