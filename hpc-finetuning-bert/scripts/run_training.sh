#!/bin/bash
# scripts/run_training.sh
# Executa o treinamento localmente (fora do Slurm) para testes rápidos

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=================================="
echo "Execução Local de Treinamento"
echo "=================================="
echo ""

# Verifica se ambiente virtual existe
if [ ! -d ".venv" ]; then
    echo "ERRO: Ambiente virtual não encontrado."
    echo "Execute primeiro: ./scripts/prepare_environment.sh"
    exit 1
fi

# Ativa ambiente
source .venv/bin/activate

# Verifica GPU/CPU
echo "--- Verificando dispositivo ---"
python -c "
import torch
print(f'CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memória: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
else:
    print('GPU ausente: execução em CPU (use partição cpu do Slurm para treino real).')
"
echo ""

# Cria diretórios de resultados
mkdir -p results/checkpoints models

# Executa treinamento
echo "--- Iniciando treinamento ---"
python src/train.py

echo ""
echo "--- Treinamento concluído ---"
echo "Modelo salvo em: models/bertimbau-lora"
echo "Checkpoints em: results/checkpoints"
echo ""

# Executa avaliação se modelo existe
if [ -d "models/bertimbau-lora" ]; then
    echo "--- Executando avaliação ---"
    python src/evaluate.py
fi

echo ""
echo "=================================="
echo "Execução local finalizada"
echo "=================================="