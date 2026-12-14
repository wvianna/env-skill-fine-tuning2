#!/bin/bash
# scripts/check_gpu.sh
# Verifica disponibilidade e status das GPUs NVIDIA; não falha em nós sem GPU (modo CPU).

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=================================="
echo "Verificação de GPU NVIDIA"
echo "=================================="
echo ""

# Verifica nvidia-smi (ausente no login mgt1 e nos nós CPU; visível no nó GPU)
if command -v nvidia-smi &> /dev/null; then
    echo "--- Informações do Driver ---"
    nvidia-smi --query-gpu=driver_version,name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader,nounits 2>&1 || true
    echo ""
    echo "--- Detalhado ---"
    nvidia-smi 2>&1 || true
    echo ""
else
    echo "AVISO: nvidia-smi não encontrado neste nó (normal no login ou em nós CPU)."
    echo "No job da partição gpu, o driver é visível no nó pedro-alvares-cabral."
    echo ""
fi

# Verifica CUDA toolkit (opcional: o wheel do PyTorch traz o runtime CUDA)
if command -v nvcc &> /dev/null; then
    echo "--- Versão CUDA (nvcc) ---"
    nvcc --version | grep "release" || true
    echo ""
else
    echo "nvcc não está no PATH (toolkit não é obrigatório; PyTorch+cu118 traz o runtime)."
    echo ""
fi

# Verifica PyTorch
echo "--- Verificação PyTorch ---"
"$PYTHON_BIN" -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA disponível: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'Versão CUDA do PyTorch: {torch.version.cuda}')
    print(f'Número de GPUs: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)')
else:
    print('GPU ausente neste nó; treinamento/inferência usarão CPU (fallback).')
" 2>&1 || {
    echo "ERRO: não foi possível importar torch com $PYTHON_BIN."
    echo "Ative o venv (.venv) ou execute scripts/prepare_environment.sh."
    exit 1
}
echo ""

echo "=================================="
echo "Verificação concluída"
echo "=================================="