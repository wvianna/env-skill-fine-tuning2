# Fine-Tuning de BERTimbau em HPC com LoRA

Estudo de caso e implementação de **fine-tuning do modelo BERTimbau Base com LoRA** para
classificação de solicitações técnicas em português (4 classes), executado em cluster HPC
com **Slurm** e ambiente reproduzível via **Spack**.

O documento-base do estudo é [`docs/memorial.md`](docs/memorial.md). A implementação está em
[`hpc-finetuning-bert/`](hpc-finetuning-bert/), com código, dados didáticos, jobs Slurm e
documentação de ambiente/validação.

---

## Visão geral

| Item | Definição |
|:--|:--|
| Modelo | `neuralmind/bert-base-portuguese-cased` (BERTimbau Base, ~110M parâmetros) |
| Adaptação | LoRA: `r=8`, `alpha=16`, `dropout=0.1`, módulos `query`/`value`, `classifier` treinável |
| Tarefa | Classificação em `HARDWARE`, `SOFTWARE`, `REDE`, `INFRAESTRUTURA` |
| Dados | 3 arquivos JSONL didáticos: 40 treino + 40 validação + 40 teste (10 por classe cada, 120 total) |
| Stack Python | Python 3.11.7 (Spack), PyTorch 2.3.0+cu118, Transformers 4.41.0, PEFT 0.11.1, Accelerate 0.31.0, scikit-learn 1.5.0 |
| Execução | Slurm 23.11.8: partição `gpu` (2× NVIDIA A2) com fallback na partição `cpu` |
| Ambiente | Spack 0.23.1, `spack.yaml` mínimo (`python@3.11.7`), `spack.lock` versionável |

![Arquitetura do pipeline de fine-tuning](images/arquitetura.svg)

---

## Estrutura do workspace

```text
env-skill-fine-tuning2/
├── README.md                  # Este arquivo (visão geral do workspace)
├── LICENSE
├── .gitignore                 # Ignora venv/caches/artefatos; versiona spack.lock e docs
├── docs/
│   ├── memorial.md            # Documento inicial do estudo de caso
│   └── artigo/                # Artigo científico em LaTeX
│       ├── artigo.pdf         # PDF final (versionado no git)
│       ├── main.tex           # Fonte principal
│       ├── references.bib     # Referências BibTeX
│       ├── sections/          # Seções do artigo
│       ├── figures/           # Figuras e diagrama TikZ
│       ├── data/              # CSV derivado das métricas
│       ├── scripts/           # make_figures.py
│       └── README.md          # Como compilar
├── images/
│   ├── arquitetura.svg        # Diagrama do pipeline de fine-tuning
│   ├── fluxo-hpc.svg          # Diagrama do fluxo Spack + Slurm
│   ├── confusion_matrix_original.png  # Matriz de confusão (original)
│   └── confusion_matrix_adapted.png   # Matriz de confusão (LoRA)
├── hpc-finetuning-bert/       # Projeto executável
│   ├── README.md              # Documentação detalhada do experimento
│   ├── spack.yaml             # Ambiente Spack por diretório
│   ├── requirements.txt       # Dependências Python (venv)
│   ├── data/                  # train.jsonl, validation.jsonl, test.jsonl
│   ├── src/                   # train.py, train_ddp.py, evaluate.py, predict.py
│   ├── scripts/               # check_gpu.sh, prepare_environment.sh, run_training.sh
│   ├── slurm/                 # finetuning_a2.slurm, finetuning_2gpu.slurm, finetuning_cpu.slurm
│   ├── results/               # Artefatos de execução (gitignored, preserva .gitkeep)
│   ├── models/                # Adaptador LoRA (gitignored, preserva .gitkeep)
│   ├── CLUSTER-INVENTORY.md   # Inventário verificado do cluster
│   ├── PROJECT-STATUS.md      # Desired/Observed/Plano/ADRs
│   ├── INSTALLATION-LOG.md    # Comandos, aprovações e erros
│   ├── VALIDATION-REPORT.md   # Testes e evidências
│   └── HANDOFF.md             # Continuidade entre agentes/sessões
├── .github/                   # Regras e skills do repositório
└── .agents/                   # Skills operacionais (Spack, Slurm, etc.)
```

---

## Fluxo de execução no cluster

![Fluxo HPC com Spack e Slurm](images/fluxo-hpc.svg)

```mermaid
flowchart TD
    A[Preparar spack.yaml] --> B[spack -e . concretize<br/>no login mgt1]
    B --> C[spack -e . install<br/>reusa python@3.11.7]
    C --> D[scripts/prepare_environment.sh<br/>venv + pip + pré-cache BERTimbau]
    D --> E{GPU disponível?}
    E -->|Sim| F[sbatch slurm/finetuning_a2.slurm<br/>ou finetuning_2gpu.slurm]
    E -->|Não| G[sbatch slurm/finetuning_cpu.slurm<br/>partição cpu]
    F --> H[treino + avaliação]
    G --> H
    H --> I[results/ + models/bertimbau-lora]
    I --> J[Atualizar VALIDATION-REPORT e HANDOFF]
```

### Cluster verificado (2026-12-14)

| Recurso | Estado verificado |
|:--|:--|
| Login | `mgt1`, Rocky Linux 8.9, 64 CPUs lógicas, 251 GiB RAM |
| Slurm | 23.11.8; partições `cpu` (default) e `gpu` |
| GPU | `pedro-alvares-cabral`, partição `gpu`, GRES `gpu:2` (2× NVIDIA A2 16 GB); em 2026-12-14 11:49: partição UP, nó MIXED, 1 GPU alocada / 1 livre |
| CPU | `bartolomeu-dias`, `vasco-da-gama` (64 CPUs e ~251 GiB por nó) |
| Spack | 0.23.1 em `/opt/software/spack` (somente leitura); árvore do usuário `/home/william.vianna/spack`; compilador `gcc@8.5.0` |
| Python | `python@3.11.7` já instalado na árvore do usuário; `ensurepip` 23.2.1 disponível para o venv |
| Rede | Login acessa Hugging Face (confirmado); internet nos nós de cálculo não verificada |

> [!WARNING]
> `nvidia-smi` não funciona no nó de login `mgt1` (driver não visível). A GPU é validada
> dentro do job da partição `gpu`; se CUDA/GPUs não estiverem visíveis, use o fallback na
> partição `cpu` (`slurm/finetuning_cpu.slurm`).

---

## Como executar

```bash
# 1. Ir ao projeto e carregar o Spack no nó de login
cd /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
source /opt/software/spack/share/spack/setup-env.sh

# 2. Concretizar/instalar o ambiente (gates A2/A3 — aprovações registradas nos docs)
spack -e . concretize
spack -e . install
spack env activate --dir .

# 3. Criar venv, instalar dependências e pré-carregar o modelo (login tem internet)
./scripts/prepare_environment.sh

# 4. Submeter o experimento (da raiz do projeto)
sbatch slurm/finetuning_a2.slurm     # 1 GPU A2
sbatch slurm/finetuning_2gpu.slurm   # 2 GPUs A2 (DDP via torchrun)
sbatch slurm/finetuning_cpu.slurm    # fallback em CPU se GPU indisponível

# 5. Monitorar e inspecionar
squeue -u "$USER"
sacct -j <JOBID> --format=JobID,State,Elapsed,MaxRSS,ExitCode
cat results/slurm-<JOBID>.out
```

Para inferência após o treino:

```bash
source .venv/bin/activate
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BERTIMBAU_MODEL_PATH="$HF_SNAPSHOT_DIR" \
  python src/predict.py "A conexão Wi-Fi está caindo constantemente"
python src/predict.py -f solicitacoes.txt
```

> [!IMPORTANT]
> `spack concretize/install` e `pip install` rodam apenas no nó de login; os nós de
> cálculo não têm internet e usam o cache HF do NFS (`BERTIMBAU_MODEL_PATH`).
> O job GPU já foi submetido e concluído (job 27589).

---

## GPU ou CPU?

| Situação | Job | Partição | Recursos |
|:--|:--|:--|:--|
| GPU disponível e driver funcional | `slurm/finetuning_a2.slurm` | `gpu` | 1 GPU A2, 4 CPUs, 32G, 1h |
| Comparar treino distribuído | `slurm/finetuning_2gpu.slurm` | `gpu` | 2 GPUs A2 (DDP), 8 CPUs, 64G, 1h30 |
| GPU indisponível / driver falha / fila | `slurm/finetuning_cpu.slurm` | `cpu` | 16 CPUs, 32G, 2h |

O código detecta o dispositivo automaticamente: `src/train.py` e `src/evaluate.py` usam
CUDA quando disponível e caem para CPU com aviso. O job GPU falha explicitamente se não
houver GPU visível.

---

## Documentação

| Arquivo | Conteúdo |
|:--|:--|
| [`hpc-finetuning-bert/README.md`](hpc-finetuning-bert/README.md) | Guia detalhado do experimento, dados, treino, avaliação, Slurm e monitoramento |
| [`docs/memorial.md`](docs/memorial.md) | Documento inicial do estudo de caso e questões para os alunos |
| [`docs/artigo/artigo.pdf`](docs/artigo/artigo.pdf) | Artigo científico final (LaTeX compilado), com resultados medidos no job 27589 |
| [`docs/artigo/README.md`](docs/artigo/README.md) | Estrutura do artigo, geração de figuras e compilação |
| [`hpc-finetuning-bert/CLUSTER-INVENTORY.md`](hpc-finetuning-bert/CLUSTER-INVENTORY.md) | Inventário verificado da infraestrutura e prefixos reais |
| [`hpc-finetuning-bert/PROJECT-STATUS.md`](hpc-finetuning-bert/PROJECT-STATUS.md) | Desired/Observed/Plano, reconciliação e ADRs |
| [`hpc-finetuning-bert/INSTALLATION-LOG.md`](hpc-finetuning-bert/INSTALLATION-LOG.md) | Operações que alteraram estado, erros e aprovações |
| [`hpc-finetuning-bert/VALIDATION-REPORT.md`](hpc-finetuning-bert/VALIDATION-REPORT.md) | Testes executados, evidências e pendências |
| [`hpc-finetuning-bert/HANDOFF.md`](hpc-finetuning-bert/HANDOFF.md) | Estado atual e continuidade entre sessões/agentes |

---

## Artigo científico

O experimento está documentado em um artigo científico em LaTeX, mantido no
repositório com o PDF final compilado:

- **PDF final**: [`docs/artigo/artigo.pdf`](docs/artigo/artigo.pdf)
- **Fontes LaTeX**: [`docs/artigo/main.tex`](docs/artigo/main.tex),
  [`docs/artigo/sections/`](docs/artigo/sections/) e
  [`docs/artigo/references.bib`](docs/artigo/references.bib)
- **Figuras reproduzíveis**: `docs/artigo/figures/` (diagrama TikZ, curvas e
  F1 por classe gerados por `docs/artigo/scripts/make_figures.py`, além das
  matrizes de confusão de `hpc-finetuning-bert/results/`)
- **Dados derivados**: [`docs/artigo/data/curvas_treinamento.csv`](docs/artigo/data/curvas_treinamento.csv)

O artigo cobre introdução, fundamentação (BERTimbau, LoRA, métricas, Spack e
Slurm), metodologia, resultados medidos no job 27589 (acurácia 0,7250 e
F1-macro 0,7303 contra 0,2500 e 0,1000 do modelo original), discussão,
limitações (dataset didático de 120 amostras, duas GPUs e fallback em CPU não
executados, ausência de monitoramento contínuo da GPU) e conclusão. O autor
aparece com afiliação marcada como `[AFILIAÇÃO A INSERIR]`.

Para regerar figuras e compilar novamente:

```bash
/usr/bin/python3 docs/artigo/scripts/make_figures.py
cd docs/artigo
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
cp build/main.pdf artigo.pdf
```

O `build/` e os arquivos temporários LaTeX são ignorados pelo `.gitignore`; o
PDF final `docs/artigo/artigo.pdf` é versionado de propósito.

---

## Estado atual

- **Ambiente**: `spack -e . concretize` + `install` executados em 2026-12-14 (29 pacotes
  reutilizados, 0 compilados; `spack.lock` gerado) e venv Python 3.11.7 com PyTorch
  2.3.0+cu118, Transformers 4.41.0, PEFT 0.11.1 preparado.
- **Execução**: job **27589** (`slurm/finetuning_a2.slurm`) concluído em 22 s na GPU
  NVIDIA A2 (`pedro-alvares-cabral`), driver 550.54.14, `CUDA disponível: True`.
- **Resultados medidos (teste, 40 amostras)**:
  - Original (cabeça não treinada): acurácia 0.2500, F1-macro 0.1000
  - BERTimbau + LoRA (25 épocas): acurácia **0.7250**, F1-macro **0.7303**
  - Δ: acurácia +0.4750, F1-macro +0.6303
  - Melhor validação: F1-macro 0.8466 (época 19); treino 7.70 s; 297.988 parâmetros
    treináveis (0.2728%)
  - Inferência (3 textos): HARDWARE 76.5%, REDE 85.3%, INFRAESTRUTURA 93.1% (3/3)
- **Preparado e não executado**: `slurm/finetuning_2gpu.slurm` (2 GPUs DDP — nó único
  tinha só 1 GPU livre) e `slurm/finetuning_cpu.slurm` (fallback CPU — GPU disponível;
  caminho CPU validado na inferência).
- **Artigo científico**: [`docs/artigo/artigo.pdf`](docs/artigo/artigo.pdf)
  (12 páginas, LaTeX compilado com `latexmk`) documenta metodologia, resultados,
  discussão e limitações; fontes em `docs/artigo/`.
- **Limitação**: dataset didático de 120 amostras (40/40/40); métricas não generalizam.

![Matriz de confusão do adaptador LoRA](images/confusion_matrix_adapted.png)

Consulte [`hpc-finetuning-bert/HANDOFF.md`](hpc-finetuning-bert/HANDOFF.md) antes de retomar.

---

## Skills utilizadas

- `spack-hpc-environment`: inventário somente leitura, reconciliação, `spack.yaml`,
  gates A1–A4, relatórios e handoff.
- `slurm-job-assistant`: planejamento de jobs, diretivas, partições/GRES verificados,
  validação estática com `validate-sbatch.sh` e fallback CPU.
- `create-readme`: estrutura e organização deste README e do README do projeto.
- `artigo-cientifico-latex`: redação, figuras reproduzíveis e compilação do
  artigo em `docs/artigo/`.

## Referências técnicas

- BERTimbau: <https://huggingface.co/neuralmind/bert-base-portuguese-cased>
- LoRA (Hu et al., 2021): <https://arxiv.org/abs/2106.09685>
- PyTorch: <https://pytorch.org/>
- Hugging Face Transformers: <https://huggingface.co/docs/transformers/>
- Hugging Face PEFT: <https://huggingface.co/docs/peft/>
- Spack: <https://spack.readthedocs.io/>
- Slurm: <https://slurm.schedmd.com/documentation.html>
- NVIDIA A2: <https://www.nvidia.com/en-us/data-center/a2/>
