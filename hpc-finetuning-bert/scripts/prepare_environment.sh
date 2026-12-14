#!/bin/bash
# scripts/prepare_environment.sh
# Prepara o ambiente computacional: ambiente Spack por diretório + venv Python 3.11 + pip.
# Requer spack.lock concretizado/instalado (após aprovações A2/A3 da skill spack-hpc-environment).

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Em shell não interativo, carrega o Spack se ainda não estiver disponível
if ! command -v spack &> /dev/null; then
    if [ -f /opt/software/spack/share/spack/setup-env.sh ]; then
        # shellcheck disable=SC1091
        source /opt/software/spack/share/spack/setup-env.sh
    else
        echo "ERRO: Spack não encontrado no PATH nem em /opt/software/spack"
        exit 1
    fi
fi

echo "=================================="
echo "Preparação do Ambiente HPC Fine-tuning"
echo "=================================="
echo ""
spack --version
echo ""

echo "--- Ativando ambiente Spack por diretório: $PROJECT_ROOT ---"
spack env activate --dir "$PROJECT_ROOT"
spack env status
echo ""

if [ ! -f "$PROJECT_ROOT/spack.lock" ]; then
    echo "ERRO: spack.lock ausente. No nó de login (mgt1), após aprovação A2/A3:"
    echo "  spack -e \"$PROJECT_ROOT\" concretize"
    echo "  spack -e \"$PROJECT_ROOT\" install"
    exit 1
fi

echo "--- Python do ambiente Spack ---"
SPACK_PYTHON="$(spack location -i python)/bin/python3"
"$SPACK_PYTHON" --version
echo ""

echo "--- Criando ambiente virtual Python ---"
VENV_DIR="$PROJECT_ROOT/.venv"
if [ -d "$VENV_DIR" ]; then
    echo "Venv já existe em $VENV_DIR"
else
    "$SPACK_PYTHON" -m venv "$VENV_DIR"
    echo "Venv criado com $SPACK_PYTHON"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "--- Verificando instalação ---"
python -c "
import torch, transformers, peft, accelerate, sklearn, numpy, tqdm
print('PyTorch:', torch.__version__)
print('Transformers:', transformers.__version__)
print('PEFT:', peft.__version__)
print('Accelerate:', accelerate.__version__)
print('Scikit-learn:', sklearn.__version__)
print('NumPy:', numpy.__version__)
print('CUDA disponível:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPUs:', torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print('  GPU', i, ':', torch.cuda.get_device_name(i))
else:
    print('GPU ausente neste nó; treinamento usará CPU (fallback).')
"

echo ""
echo "--- Pré-carregando BERTimbau no cache compartilhado (login com internet) ---"
python - <<'EOF' || echo "AVISO: falha ao pré-carregar o modelo; verifique internet/cache HF."
from transformers import AutoTokenizer, AutoModelForSequenceClassification
name = "neuralmind/bert-base-portuguese-cased"
AutoTokenizer.from_pretrained(name)
AutoModelForSequenceClassification.from_pretrained(name, num_labels=4)
print("Modelo e tokenizer em cache.")
EOF

echo ""
echo "=================================="
echo "Ambiente preparado com sucesso!"
echo "=================================="
echo ""
echo "Para usar o ambiente em novas sessões:"
echo "  source \"$(spack location -r)/share/spack/setup-env.sh\""
echo "  spack env activate --dir \"$PROJECT_ROOT\""
echo "  source .venv/bin/activate"