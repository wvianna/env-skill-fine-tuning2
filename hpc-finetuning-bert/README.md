# HPC Fine-tuning BERTimbau com LoRA

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.41-yellow.svg)](https://huggingface.co/docs/transformers/)
[![PEFT](https://img.shields.io/badge/PEFT-0.11-green.svg)](https://huggingface.co/docs/peft/)
[![Slurm](https://img.shields.io/badge/Slurm-HPC-orange.svg)](https://slurm.schedmd.com/)
[![Spack](https://img.shields.io/badge/Spack-Env-purple.svg)](https://spack.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

> **Estudo de caso didático**: Fine-tuning de modelo BERTimbau (Português) com LoRA em HPC com GPUs NVIDIA A2, gerenciado por Slurm e Spack.

---

## 📋 Sumário

- [Visão Geral](#-visão-geral)
- [Arquitetura do Projeto](#-arquitetura-do-projeto)
- [Pré-requisitos](#-pré-requisitos)
- [Instalação Rápida](#-instalação-rápida)
- [Estrutura de Diretórios](#-estrutura-de-diretórios)
- [Preparação dos Dados](#-preparação-dos-dados)
- [Ambiente Computacional (Spack)](#-ambiente-computacional-spack)
- [Treinamento](#-treinamento)
- [Avaliação](#-avaliação)
- [Inferência](#-inferência)
- [Execução no Slurm](#-execução-no-slurm)
- [Treinamento Distribuído (2 GPUs)](#-treinamento-distribuído-2-gpus)
- [Monitoramento](#-monitoramento)
- [Resultados Esperados](#-resultados-esperados)
- [Referências](#-referências)

---

## 🎯 Visão Geral

Este projeto implementa um **classificador de solicitações técnicas em português** utilizando fine-tuning do modelo **BERTimbau Base** (`neuralmind/bert-base-portuguese-cased`) com **LoRA (Low-Rank Adaptation)**.

### Problema

Classificar automaticamente solicitações de suporte técnico em 4 categorias:

| Classe | Categoria | Descrição |
|:------:|:----------|:----------|
| 0 | **HARDWARE** | Problemas com computador, memória, periféricos |
| 1 | **SOFTWARE** | Problemas com programas, sistemas operacionais |
| 2 | **REDE** | Problemas de conexão, acesso à Internet |
| 3 | **INFRAESTRUTURA** | Problemas elétricos, climatização |

### Por que BERTimbau + LoRA?

```mermaid
graph LR
    A[BERTimbau Base<br/>110M parâmetros<br/>Pré-treinado em PT-BR] --> B[Adiciona Camada<br/>Classificação 4 classes]
    B --> C[LoRA r=8, α=16<br/>Apenas 0.5% parâmetros<br/>treináveis]
    C --> D[Fine-tuning<br/>Rápido, eficiente<br/>Baixa memória GPU]
```

**Vantagens do LoRA:**
- ✅ Reduz parâmetros treináveis de ~109M para ~298K (0,27%)
- ✅ Menor consumo de memória GPU (cabe em A2 16GB)
- ✅ Treinamento mais rápido
- ✅ Fácil armazenamento de múltiplos adaptadores

---

## 🏗️ Arquitetura do Projeto

```mermaid
flowchart TD
    subgraph "Dados"
        A[train.jsonl] --> B[Tokenização BERTimbau]
        C[validation.jsonl] --> B
        D[test.jsonl] --> B
    end

    subgraph "Modelo"
        E[BERTimbau Base<br/>neuralmind/bert-base-portuguese-cased] --> F[LoRA Config<br/>r=8, α=16, dropout=0.1]
        F --> G[Camada Classificador<br/>4 saídas]
    end

    subgraph "Treinamento"
        B --> H[Trainer HuggingFace]
        G --> H
        H --> I[Fine-tuning 5 épocas<br/>batch=8, lr=2e-4]
    end

    subgraph "Resultados"
        I --> J[Adaptador LoRA Salvo]
        J --> K[Avaliação Métricas]
        K --> L[Matriz Confusão]
        K --> M[Comparação Original vs Adaptado]
    end

    style A fill:#e1f5fe; color:black
    style C fill:#e1f5fe; color:black
    style D fill:#e1f5fe; color:black
    style E fill:#f3e5f5; color:black
    style F fill:#fff3e0; color:black
    style G fill:#fff3e0; color:black
    style H fill:#e8f5e9; color:black
    style I fill:#e8f5e9; color:black
    style J fill:#fce4ec; color:black
    style K fill:#fce4ec; color:black
    style L fill:#fce4ec; color:black
    style M fill:#fce4ec; color:black
```

---

## 📦 Pré-requisitos

### Cluster verificado (2026-12-14)

| Item | Valor verificado |
|:--|:--|
| Login | `mgt1` (Rocky Linux 8.9, 64 CPUs lógicas, 251 GiB RAM) |
| GPU | Nó `pedro-alvares-cabral`, partição `gpu`, 2× NVIDIA A2 16 GB (GRES `gpu:2`) |
| CPU | Partição `cpu`: `bartolomeu-dias` e `vasco-da-gama` (64 CPUs e ~251 GiB por nó) |
| Slurm | 23.11.8; partições `cpu` (default) e `gpu` |
| Spack | 0.23.1 em `/opt/software/spack` (somente leitura); árvore do usuário `/home/william.vianna/spack` |
| Python | `python@3.11.7` na árvore do usuário (venv com `ensurepip` 23.2.1) |
| Compilador | `gcc@8.5.0` |

### Hardware e software do experimento
- **GPU**: NVIDIA A2 (16 GB VRAM) × 1 ou 2; **fallback CPU** com 16 CPUs na partição `cpu`
- **RAM**: 32 GB por job (1 GPU) / 64 GB (2 GPUs)
- **Python**: 3.11 (venv) com PyTorch 2.3.0+cu118, Transformers 4.41.0, PEFT 0.11.1
- **CUDA**: runtime embutido no wheel do PyTorch; toolkit/cuDNN do cluster não são declarados no Spack
- **Atenção**: no login `mgt1` o `nvidia-smi` não funciona; valide a GPU dentro do job ou via `srun` (somente com autorização)

### Verificação rápida

```bash
source /opt/software/spack/share/spack/setup-env.sh
spack --version
spack -e . find
sinfo -o "%P %a %t %N %G"
squeue -u "$USER"
```

---

## ⚡ Instalação Rápida

```bash
cd /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
source /opt/software/spack/share/spack/setup-env.sh

# 1. Concretize e instale o ambiente Spack no nó de login (após aprovação A2/A3)
spack -e . concretize
spack -e . install
spack env activate --dir .

# 2. Crie o venv, instale dependências e pré-carregue o modelo (login tem internet)
./scripts/prepare_environment.sh

# 3. Ative o ambiente em novas sessões
spack env activate --dir /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
source .venv/bin/activate
./scripts/check_gpu.sh

# 4. Submeta o job (da raiz do projeto)
sbatch slurm/finetuning_a2.slurm     # 1 GPU (ou finetuning_2gpu.slurm)
sbatch slurm/finetuning_cpu.slurm    # fallback em CPU se GPU indisponível
```

> [!NOTE]
> O ambiente já foi concretizado/instalado (`spack.lock` presente) e o venv preparado
> em 2026-12-14. O job de validação `27589` completou com sucesso na GPU A2.

> [!IMPORTANT]
> `spack concretize`, `spack install` e `pip install` devem rodar no nó de login (`mgt1`), nunca em nó de cálculo. O job apenas ativa o ambiente e usa o venv já pronto.

---

## 📁 Estrutura de Diretórios

```text
hpc-finetuning-bert/
│
├── README.md                 # Este arquivo
├── LICENSE
├── spack.yaml                # Ambiente Spack mínimo (python@3.11.7)
├── spack.lock                # Gerado por spack concretize (versionável)
├── requirements.txt          # Dependências Python (pip)
│
├── data/                     # Dados JSONL didáticos (120 amostras)
│   ├── train.jsonl           # 40 (10/classe) - Treinamento
│   ├── validation.jsonl      # 40 (10/classe) - Validação
│   └── test.jsonl            # 40 (10/classe) - Teste final
│
├── src/                      # Código fonte Python
│   ├── train.py              # Treino GPU ou CPU (auto-detecta dispositivo)
│   ├── train_ddp.py          # Wrapper DDP: usa train.py via torchrun
│   ├── evaluate.py           # Avaliação + comparação Original vs LoRA
│   └── predict.py            # Inferência interativa/batch
│
├── scripts/                  # Scripts auxiliares
│   ├── check_gpu.sh          # Verifica GPU/CUDA/PyTorch (não falha sem GPU)
│   ├── prepare_environment.sh # Ativa env Spack, cria venv, pip, pré-cache
│   └── run_training.sh       # Execução local (teste; prefira Slurm)
│
├── slurm/                    # Jobs Slurm
│   ├── finetuning_a2.slurm   # 1 GPU A2 (partição gpu)
│   ├── finetuning_2gpu.slurm # 2 GPUs A2 DDP (partição gpu)
│   └── finetuning_cpu.slurm  # Fallback em CPU (partição cpu)
│
├── results/                  # Resultados (gitignored; preserva .gitkeep)
│   ├── checkpoints/          # Checkpoints do Trainer
│   ├── slurm-*.out/.err      # Logs Slurm
│   ├── metrics.json          # Métricas de treino (após execução)
│   ├── evaluation_results.json
│   └── confusion_matrix_*.png
│
├── models/                   # Modelos salvos (gitignored; preserva .gitkeep)
│   └── bertimbau-lora/       # Adaptador LoRA + tokenizer (após execução)
│
├── CLUSTER-INVENTORY.md      # Inventário verificado do cluster
├── PROJECT-STATUS.md         # Desired/Observed/Plano/ADRs
├── INSTALLATION-LOG.md       # Operações e aprovações
├── VALIDATION-REPORT.md      # Testes e evidências
└── HANDOFF.md                # Continuidade entre sessões/agentes
```

---

## 📊 Preparação dos Dados

### Formato JSONL

Cada linha é um JSON independente:

```json
{"text": "O computador não liga quando pressiono o botão de energia.", "label": 0}
{"text": "Não consigo acessar o sistema operacional depois da última atualização.", "label": 1}
```

### Divisão dos dados (dataset didático: 120 amostras)

O conjunto incluído já está separado em três arquivos, cada um com 40 amostras
(10 por classe: HARDWARE, SOFTWARE, REDE, INFRAESTRUTURA):

| Conjunto | Amostras | Finalidade |
|:--------|---------:|:-----------|
| Treino | 40 (10/classe) | Ajustar parâmetros LoRA |
| Validação | 40 (10/classe) | Acompanhar treinamento / escolher melhor modelo |
| Teste | 40 (10/classe) | Avaliação final |

> **Nota**: O dataset é **didático** (120 amostras). Para um novo conjunto, use divisão estratificada 70/15/15 do memorial e centenas/milhares de amostras por classe para produção. O `wc -l` mostra 39 porque a última linha não tem newline final.

### Criar seus próprios dados

```bash
# Exemplo: converter CSV para JSONL
python -c "
import pandas as pd, json
df = pd.read_csv('seus_dados.csv')
with open('data/train.jsonl', 'w') as f:
    for _, row in df.iterrows():
        f.write(json.dumps({'text': row['texto'], 'label': row['label']}) + '\n')
"
```

---

## 🔧 Ambiente Computacional (Spack)

O ambiente é por **diretório** (`spack.yaml` na raiz de `hpc-finetuning-bert/`).
Configuração mínima validada contra o schema do Spack 0.23.1:

```yaml
spack:
  specs:
  - python@3.11.7

  view: true

  concretizer:
    unify: true

  config:
    install_tree:
      root: /home/william.vianna/spack
```

- `python@3.11.7` já está instalado na árvore do usuário; a concretização deve reutilizá-lo (sem compilação).
- CUDA/cuDNN **não** são declarados: o wheel `torch==2.3.0+cu118` traz o runtime CUDA e usa o driver NVIDIA do nó. O toolkit 11.8.0 também existe na árvore do usuário, se for necessário compilar código CUDA no futuro.
- `spack.yaml` e `spack.lock` são versionados (`.gitignore` não os ignora).

### Fluxo Spack

```mermaid
flowchart LR
    A[spack.yaml] --> B[spack env activate --dir .]
    B --> C[spack concretize<br/>no login mgt1]
    C --> D[spack.lock versionado]
    D --> E[spack install<br/>reusa python@3.11.7]
    E --> F[spack env activate --dir .]
    F --> G[python -m venv .venv]
    G --> H[pip install -r requirements.txt]
    H --> I[Pré-cache BERTimbau no login]
```

### Comandos principais (nó de login)

```bash
source /opt/software/spack/share/spack/setup-env.sh

# Ativar o ambiente por diretório
spack env activate --dir /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert

# Concretizar (gera spack.lock) e instalar — exigem aprovação A2/A3
spack -e . concretize
spack -e . install

# Verificar
spack -e . find
spack location -i python
```

> [!WARNING]
> Nunca rode `spack concretize`, `spack install` ou `spack spec` em nó de cálculo. O nó de login `mgt1` é o local de planejamento/concretização; os jobs usam o `spack.lock` e o venv já preparados.

---

## 🏋️ Treinamento

### Single GPU (src/train.py)

```bash
# Ativa ambiente (teste local; para treino real use Slurm)
source /opt/software/spack/share/spack/setup-env.sh
spack env activate --dir /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
source .venv/bin/activate

# Executa (detecta GPU; sem GPU usa CPU automaticamente)
python src/train.py
```

**Principais hiperparâmetros:**

| Parâmetro | Valor | Descrição |
|:----------|:-----:|:----------|
| Épocas | 25 (`TRAIN_EPOCHS`) | Ciclos completos no dataset |
| Batch size | 8 (`TRAIN_BATCH_SIZE`) | Amostras por step por GPU |
| Learning rate | 5e-4 (`TRAIN_LEARNING_RATE`) | Taxa de aprendizado LoRA |
| Warmup | 10% | Aquecimento do LR |
| Weight decay | 0.01 | Regularização L2 |
| Max length | 128 | Tokens máximos por amostra |
| LoRA r | 8 | Rank das matrizes de baixa ordem |
| LoRA α | 16 | Escala de adaptação |
| Dropout | 0.1 | Regularização LoRA |
| Target modules | query, value | Camadas de atenção alvo |

> [!NOTE]
> O exemplo do memorial (5 épocas, lr 2e-4, batch 8) gera apenas 25 passos de
> otimização com as 40 amostras de treino e o adaptador colapsa em uma classe
> (F1-macro 0.083, medido no job 27588). Os defaults foram ajustados para 25 épocas
> e lr 5e-4, sobrescrevíveis por variáveis de ambiente (`TRAIN_EPOCHS`,
> `TRAIN_LEARNING_RATE`, `TRAIN_BATCH_SIZE`).

### Saída esperada (estrutura; valores dependem do dispositivo/nó)

```
GPU disponível: NVIDIA A2            # ou aviso de fallback CPU
Número de GPUs: 1
Memória GPU 0: 16.00 GB

Carregando tokenizer: neuralmind/bert-base-portuguese-cased
Carregando modelo: neuralmind/bert-base-portuguese-cased

Configurando LoRA...
trainable params: ... || all params: ... || trainable%: ...

Carregando datasets...
Tamanho do treino: 40
Tamanho da validação: 40

Iniciando fine-tuning...
...
Fine-tuning concluído com sucesso!
Métricas salvas em: results/metrics.json
```

### Modelo salvo

```
models/bertimbau-lora/
├── adapter_config.json    # Config LoRA
├── adapter_model.safetensors  # Pesos LoRA
├── tokenizer.json         # Tokenizer
├── tokenizer_config.json
└── special_tokens_map.json
```

---

## 📈 Avaliação

### Comparação: Original vs Adaptado

```bash
python src/evaluate.py
```

**Saída medida (job 27589, 2026-12-14, GPU NVIDIA A2):**

```
============================================================
RESULTADOS: MODELO ORIGINAL (BERTimbau base)
============================================================
Acurácia:           0.2500
F1-score (macro):   0.1000
Precision (macro):  0.0625
Recall (macro):     0.2500

--- Por Classe ---
HARDWARE        | P: 0.2500 | R: 1.0000 | F1: 0.4000 | Sup: 10
SOFTWARE        | P: 0.0000 | R: 0.0000 | F1: 0.0000 | Sup: 10
REDE            | P: 0.0000 | R: 0.0000 | F1: 0.0000 | Sup: 10
INFRAESTRUTURA  | P: 0.0000 | R: 0.0000 | F1: 0.0000 | Sup: 10

============================================================
RESULTADOS: MODELO ADAPTADO (BERTimbau + LoRA)
============================================================
Acurácia:           0.7250
F1-score (macro):   0.7303
Precision (macro):  0.7688
Recall (macro):     0.7250

--- Por Classe ---
HARDWARE        | P: 0.6000 | R: 0.6000 | F1: 0.6000 | Sup: 10
SOFTWARE        | P: 0.6000 | R: 0.9000 | F1: 0.7200 | Sup: 10
REDE            | P: 0.8750 | R: 0.7000 | F1: 0.7778 | Sup: 10
INFRAESTRUTURA  | P: 1.0000 | R: 0.7000 | F1: 0.8235 | Sup: 10

Δ Acurácia:           +0.4750
Δ F1-score (macro):   +0.6303
Δ Precision (macro):  +0.7063
Δ Recall (macro):     +0.4750
```

> [!NOTE]
> O modelo original tem a cabeça de classificação recém-inicializada (não treinada),
> por isso sua acurácia é 25% (uma classe de maioria trivial). O F1 de validação máximo
> foi 0.8466 na época 19; no conjunto de teste (40 amostras) o resultado real foi 0.725
> de acurácia. Dataset didático pequeno: não há conclusão de produção.

### Matrizes de Confusão

Geradas automaticamente em `results/` (e copiadas para `../images/`):

| Arquivo | Descrição |
|:--------|:----------|
| `../images/confusion_matrix_original.png` | Modelo base (cabeça de classificação não treinada) |
| `../images/confusion_matrix_adapted.png` | Modelo com LoRA após fine-tuning |

![Matriz de confusão do modelo original](../images/confusion_matrix_original.png)

![Matriz de confusão do modelo adaptado com LoRA](../images/confusion_matrix_adapted.png)

```mermaid
graph LR
    subgraph "Original (sem fine-tuning)"
        O1[Predições da cabeça não treinada] --> O2[Registradas em evaluation_results.json]
    end

    subgraph "Adaptado (após LoRA)"
        A1[Predições do adaptador treinado] --> A2[Comparação com Original]
    end

    style O1 fill:#ffcdd2
    style A1 fill:#c8e6c9
```

---

## 🔮 Inferência

### Modo Interativo

```bash
python src/predict.py
```

```
============================================================
MODO INTERATIVO - Classificador de Solicitações Técnicas
============================================================
Digite uma solicitação (ou 'sair' para encerrar):
------------------------------------------------------------

> Meu monitor não liga e a luz está piscando

  Classificação: HARDWARE
  Confiança:     94.52%
  Probabilidades:
    HARDWARE        94.52% ████████████████████
    SOFTWARE         2.11% ██
    REDE             1.87% ██
    INFRAESTRUTURA   1.50% █
```

### Linha de Comando

```bash
# Texto único
python src/predict.py "A internet está muito lenta no laboratório"

# Múltiplos textos
python src/predict.py "PC não liga" "Sistema travou" "Rede caiu"

# Arquivo (um por linha)
python src/predict.py -f solicitacoes.txt
```

### Saída programática

```python
from src.predict import predict, load_model
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, tokenizer = load_model(device)

result = predict("O ar-condicionado parou de gelar", model, tokenizer, device)
print(result)
# {'label': 'INFRAESTRUTURA', 'label_id': 3, 'confidence': 0.92, 'all_probs': {...}}
```

---

## ⚙️ Execução no Slurm

### 1 GPU (slurm/finetuning_a2.slurm)

```bash
# Submete job
sbatch slurm/finetuning_a2.slurm

# Monitora
squeue -u $USER
# JOBID PARTITION     NAME     USER ST       TIME  NODES NODELIST(REASON)
# 12345 gpu       bertimba user    R       2:34      1 pedro-alvares-cabral

# Ver logs em tempo real
tail -f results/slurm-12345.out

# Ver resultado final
cat results/slurm-12345.out
```

**Principais diretivas SBATCH:**

```bash
#SBATCH --partition=gpu        # partição GPU do cluster (#SBATCH --partition=cpu no fallback)
#SBATCH --nodes=1              # 1 nó
#SBATCH --ntasks=1             # 1 tarefa (processo)
#SBATCH --cpus-per-task=4      # 4 CPUs para dataloader
#SBATCH --gres=gpu:1           # 1 GPU
#SBATCH --time=01:00:00        # 1 hora walltime
#SBATCH --mem=32G              # 32 GB RAM
```

### Fallback em CPU (GPU indisponível)

Se a partição `gpu` estiver sem GPU livre ou o driver falhar, use o job da partição `cpu`:

```bash
sbatch slurm/finetuning_cpu.slurm
```

| Recurso | GPU (1 GPU) | CPU (fallback) |
|:--|:--|:--|
| Partição | `gpu` | `cpu` |
| CPUs | 4 | 16 |
| GPUs (GRES) | `gpu:1` | — |
| Memória | 32G | 32G |
| Tempo | 01:00:00 | 02:00:00 |

O código (`src/train.py`, `src/evaluate.py`) detecta automaticamente CUDA; sem GPU, imprime aviso e executa em CPU com `OMP_NUM_THREADS`/`MKL_NUM_THREADS` iguais às CPUs alocadas.

---

## 🚀 Treinamento Distribuído (2 GPUs)

### DDP com torchrun

```mermaid
flowchart TD
    A[torchrun --nproc_per_node=2] --> B[Processo Rank 0<br/>GPU 0]
    A --> C[Processo Rank 1<br/>GPU 1]
    B --> D[DistributedSampler<br/>Divide dados]
    C --> D
    D --> E[Forward/Backward<br/>Local]
    E --> F[All-Reduce Gradientes<br/>NCCL]
    F --> G[Atualiza Pesos<br/>Sincronizados]
    G --> H[Repete]
```

### Script DDP (src/train_ddp.py)

`src/train_ddp.py` é um wrapper fino que chama `main()` de `src/train.py`. Quando
iniciado com `torchrun`, o `Trainer` do Hugging Face inicializa automaticamente o
processo distribuído (NCCL em GPU, Gloo em CPU), usa `DistributedSampler` e sincroniza
gradientes; o salvamento do adaptador e das métricas ocorre apenas no processo principal
(`trainer.is_world_process_zero()`).

```python
# src/train_ddp.py
from train import main

if __name__ == "__main__":
    main()
```

### Submissão 2 GPUs

```bash
sbatch slurm/finetuning_2gpu.slurm
```

**Diretivas 2 GPUs:**

```bash
#SBATCH --cpus-per-task=8      # 8 CPUs (4 por GPU)
#SBATCH --gres=gpu:2           # 2 GPUs
#SBATCH --time=01:30:00        # Mais tempo para overhead DDP
#SBATCH --mem=64G              # Mais memória
```

### Quando usar 2 GPUs?

| Cenário | Recomendação |
|:--------|:-------------|
| Dataset pequeno (< 1K amostras) | **1 GPU** (overhead DDP > ganho) |
| Dataset médio (1K-10K) | Testar ambos |
| Dataset grande (> 10K) | **2+ GPUs** |
| Batch size limitado por VRAM | 2 GPUs = batch efetivo 2x |

> **Importante**: Para datasets didáticos pequenos, 2 GPUs pode ser **mais lento** devido ao overhead de comunicação NCCL.

---

## 📊 Monitoramento

### Durante execução (terminal separado)

```bash
# Watch nvidia-smi (atualiza a cada 1s)
watch -n 1 nvidia-smi

# Ou com mais detalhes
watch -n 1 'nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv'
```

### Métricas chave

| Métrica | Alvo saudável | Ação se alto |
|:--------|:--------------|:-------------|
| GPU Utilization | 80-95% | Aumente batch size |
| Memory Used | < 90% VRAM | Reduza batch size / max_length |
| Temperature | < 80°C | Verifique cooling |
| Power Draw | < TDP (A2: 60W) | Normal |

### Logs Slurm

```bash
# Stdout (prints do Python)
cat results/slurm-27589.out

# Stderr (warnings, errors)
cat results/slurm-27589.err

# Métricas de eficiência (após job; `seff` não está instalado neste cluster)
sacct -j 27589 --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

---

## 📊 Resultados

### Entregáveis gerados (job 27589)

```
results/
├── metrics.json                    # Métricas de treino (Trainer)
├── evaluation_results.json         # Comparação completo Original vs LoRA
├── confusion_matrix_original.png   # Matriz confusão modelo base
├── confusion_matrix_adapted.png    # Matriz confusão modelo LoRA
└── slurm-*.out/.err               # Logs de execução

models/
└── bertimbau-lora/                # Adaptador LoRA treinado
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── tokenizer files...
```

### Resultados medidos (job 27589)

Metadados do job: `JobID 27589`, partição `gpu`, nó `pedro-alvares-cabral`,
`gres/gpu:1`, 4 CPUs, 32 GB RAM, limite 1h, `Elapsed 00:00:22` (22 s),
ExitCode `0:0`, driver NVIDIA `550.54.14`, GPU `NVIDIA A2` 15356 MiB,
PyTorch `2.3.0+cu118`, CUDA do PyTorch `11.8`.

| Métrica | Modelo Original | Modelo LoRA (25 épocas) | Δ |
|:--------|:---------------:|:-----------:|--:|
| Acurácia (teste, 40) | 0.2500 | 0.7250 | +0.4750 |
| F1-macro (teste) | 0.1000 | 0.7303 | +0.6303 |
| Precisão macro | 0.0625 | 0.7688 | +0.7063 |
| Recall macro | 0.2500 | 0.7250 | +0.4750 |
| Melhor F1-macro (validação) | — | 0.8466 (época 19) | — |
| Tempo de treino | — | 7.70 s (129.9 amostras/s) | — |
| Parâmetros treináveis | — | 297.988 / 109.224.200 (0.2728%) | — |

> [!NOTE]
> O job 27589 usou o cache local do BERTimbau (nós de cálculo não têm internet) e
> hiperparâmetros ajustados ao dataset de 40 amostras (25 épocas, lr 5e-4).
> O excesso de ajuste no conjunto minúsculo limita a generalização; o memorial
> alerta que um dataset didático pequeno não permite conclusões de produção.

---

## 📚 Documentação Spack (Reprodutibilidade)

Este projeto segue as práticas do **Spack HPC Environment** para garantir reprodutibilidade total. Os seguintes arquivos documentam o ambiente:

| Arquivo | Descrição |
|:--------|:----------|
| [`CLUSTER-INVENTORY.md`](CLUSTER-INVENTORY.md) | Inventário completo do cluster (HW, SW, Slurm, Spack, externos) |
| [`PROJECT-STATUS.md`](PROJECT-STATUS.md) | Estado do projeto: Desired/Observed/Plan, decisões técnicas (ADR), aprovações |
| [`INSTALLATION-LOG.md`](INSTALLATION-LOG.md) | Log cronológico de operações que alteraram estado |
| [`VALIDATION-REPORT.md`](VALIDATION-REPORT.md) | Relatório de validação com testes, critérios e evidências |
| [`HANDOFF.md`](HANDOFF.md) | Continuidade entre sessões/agentes (22 itens obrigatórios) |

### Gates de Aprovação

| Gate | Descrição | Status |
|:-----|:----------|:-------|
| **A1** | Planejamento: ambiente mínimo `python@3.11.7` + runtime CUDA via wheel | ✅ Aprovado (2026-12-14) |
| **A2** | Preparação: `spack.yaml` validado + `spack -e . concretize` | ✅ Executado (2026-12-14 11:54) |
| **A3** | Instalação: `spack -e . install` + venv + `pip install` | ✅ Executado (2026-12-14 11:54-12:00) |
| **A4** | Validação operacional: Job Slurm + métricas | ✅ Executado (job 27589, 2026-12-14 12:05) |

> **Regra**: Silêncio não é aprovação. Cada gate requer aprovação explícita registrada em `INSTALLATION-LOG.md`.

### Fluxo de Trabalho Spack

```mermaid
flowchart TD
    A[CLUSTER-INVENTORY.md] --> B[PROJECT-STATUS.md<br/>Desired/Observed/Plan]
    B --> C{A1: Aprova plano<br/>revisado?}
    C -->|Sim| D[spack.yaml mínimo<br/>python@3.11.7]
    D --> E{spack concretize<br/>no login}
    E --> F{spack.lock<br/>gerado}
    F --> G{A2: Aprova<br/>Concretização?}
    G -->|Sim| H[spack install]
    H --> I[venv + pip install]
    I --> J{A3: Aprova<br/>Instalação?}
    J -->|Sim| K[Job Slurm: GPU ou CPU]
    K --> L{VALIDATION-REPORT.md<br/>APROVADO?}
    L -->|Sim| M[Resultados reais + relatório]
    L -->|Não| N[Debug + Iterar]
```

---

## 📚 Referências

### Modelo e Frameworks
- **BERTimbau**: https://huggingface.co/neuralmind/bert-base-portuguese-cased
- **PyTorch**: https://pytorch.org/
- **Transformers**: https://huggingface.co/docs/transformers/
- **PEFT/LoRA**: https://huggingface.co/docs/peft/

### Paper LoRA
- **LoRA: Low-Rank Adaptation of Large Language Models** (Hu et al., 2021)
  - https://arxiv.org/abs/2106.09685

### Infraestrutura HPC
- **Spack**: https://spack.readthedocs.io/
- **Slurm**: https://slurm.schedmd.com/documentation.html
- **NVIDIA A2**: https://www.nvidia.com/en-us/data-center/a2/
- **PyTorch DDP**: https://pytorch.org/tutorials/intermediate/ddp_tutorial.html

### Métricas
- **Scikit-learn**: https://scikit-learn.org/stable/modules/model_evaluation.html

---

## 🎓 Questões para Estudo

1. **Qual a diferença entre treinamento do zero e fine-tuning?**
2. **Por que utilizar um modelo pré-treinado como BERTimbau?**
3. **Qual a função do tokenizer no pipeline?**
4. **O que é LoRA e como reduz parâmetros treináveis?**
5. **Por que separar treino/validação/teste de forma estratificada?**
6. **O que a matriz de confusão revela sobre erros por classe?**
7. **Como o Spack garante reprodutibilidade do ambiente?**
8. **Qual o papel do Slurm na execução em HPC?**
9. **Quando o treinamento distribuído (DDP) traz ganho real?**
10. **Como monitorar se a GPU está sendo bem utilizada?**

---

## 📄 Licença

MIT License - veja [LICENSE](LICENSE) para detalhes.

---

## 🤝 Contribuição

1. Fork o projeto
2. Crie branch: `git checkout -b feature/nova-funcionalidade`
3. Commit: `git commit -m 'Adiciona nova funcionalidade'`
4. Push: `git push origin feature/nova-funcionalidade`
5. Abra Pull Request

---

<div align="center">

**Desenvolvido para fins didáticos - Estudo de Caso HPC + IA**

*Fine-tuning eficiente com LoRA em GPUs NVIDIA A2 gerenciadas por Slurm/Spack*

</div>