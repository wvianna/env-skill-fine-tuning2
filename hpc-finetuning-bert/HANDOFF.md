# HANDOFF — hpc-finetuning-bert

> Última atualização: **2026-12-14 12:06 (conclusão)**
> Estado geral: **Ambiente Spack concretizado/instalado, venv pronto, treinamento 1 GPU concluído (job 27589), avaliação e inferência validadas; 2 GPUs (DDP) e fallback CPU preparados e não executados**
> Sessão/agente: execução dos testes · Nó de trabalho: mgt1

## 1. Identificação

- Projeto: hpc-finetuning-bert
- Diretório: /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
- Responsável: william.vianna
- Regras permanentes: `.github/copilot-instructions.md`, skills `spack-hpc-environment`, `slurm-job-assistant`

## 2. Objetivo do usuário

Fine-tuning do modelo BERTimbau Base (`neuralmind/bert-base-portuguese-cased`) com LoRA (r=8, α=16, dropout=0.1) para classificação de solicitações técnicas em português (4 classes), executado em HPC com GPUs NVIDIA A2 gerenciado por Slurm, com ambiente reprodutível via Spack.

## 3. Requisitos originais

| ID | Requisito | Tipo | Status |
|---|---|---|---|
| FR-001 | Ambiente Python 3.11 com PyTorch 2.3.0+cu118 (GPU ou CPU) | funcional | VALIDADO (venv exit 0; CUDA True no job GPU) |
| FR-002 | Modelo BERTimbau + LoRA treinado (25 épocas) | funcional | VALIDADO (job 27589; F1 teste 0.730) |
| FR-003 | Treinamento single-GPU via Slurm | funcional | VALIDADO (job 27589 COMPLETED, exit 0, 22s) |
| FR-004 | Treinamento multi-GPU (2× A2) via DDP + torchrun | funcional | PREPARADO — NÃO EXECUTADO (1 GPU livre no nó) |
| FR-005 | Avaliação comparativa Original vs LoRA | funcional | VALIDADO (0.725/0.730 vs 0.250/0.100) |
| FR-006 | Inferência interativa e batch | funcional | VALIDADO (3/3 textos corretos) |
| FR-007 | Fallback em CPU (partição cpu) quando GPU indisponível | funcional | CÓDIGO VALIDADO EM CPU; job CPU validado estaticamente; NÃO EXECUTADO |
| NFR-001 | Ambiente Spack reprodutível (spack.yaml + spack.lock) | não funcional | CONCLUÍDO (spack.lock 39404 bytes) |
| NFR-002 | Reutilizar instalações da árvore do usuário; runtime CUDA via wheel | não funcional | CONCLUÍDO (0 compilações; 29 pacotes reutilizados) |
| NFR-003 | Execução em partição gpu com GRES gpu:1/2; fallback cpu | não funcional | VALIDADO gpu:1 (job 27589); gpu:2/CPU preparados |

Dataset: 120 amostras (40 treino / 40 validação / 40 teste; 10 por classe em cada).

## 4. Arquitetura da infraestrutura

- Nó de login: mgt1 (Rocky Linux 8.9, 64 CPUs AMD EPYC 7302, 251 GiB RAM)
- Nó GPU: pedro-alvares-cabral (1 nó, 2× NVIDIA A2 16GB, partição `gpu`, GRES `gpu:2`)
- Estado GPU (2026-12-14 11:49): partição `gpu` UP, nó MIXED, 1 GPU alocada / 1 livre; driver não visível no login
- Partições Slurm: `cpu` (bartolomeu-dias, vasco-da-gama), `gpu` (pedro-alvares-cabral); Slurm 23.11.8
- NFS: /home (77T), /opt/software (Spack institucional)
- Spack: 0.23.1 institucional em /opt/software/spack (somente leitura), install_tree usuário em /home/william.vianna/spack (projeção `{hash}` completo)
- Fallback CPU: `slurm/finetuning_cpu.slurm` na partição `cpu` (16 CPUs, 32G, 2h)

Detalhe em `CLUSTER-INVENTORY.md`.

## 5. Inventário realizado

- Arquivo: `CLUSTER-INVENTORY.md`
- Data: 2026-12-14 11:23
- Comandos: `scripts/inspect-hpc.sh`, `scripts/inspect-spack.sh`
- Itens posteriormente verificados (2026-12-14):
  - Driver GPU no nó de cálculo: NVIDIA 550.54.14 / CUDA 12.4 / A2 15356 MiB (job 27589)
  - Internet nos nós de cálculo: **indisponível** (`[Errno 101] Network is unreachable`, jobs 27586/27587)
  - openblas 0.3.26 e openmpi 5.0.3 presentes na árvore do usuário (`spack find`)
  - Versão do Slurm: 23.11.8 (`scontrol show node`)

## 6. Estado do Spack

| Item | Valor |
|---|---|
| Versão | 0.23.1 |
| Raiz | /opt/software/spack (institucional, somente leitura) |
| `install_tree` | /home/william.vianna/spack (usuário, gravável; projeção `{hash}` completo) |
| Compiladores registrados | gcc@8.5.0 (rocky8-x86_64) |
| Ambiente | ambiente por diretório em `hpc-finetuning-bert/` (`spack.yaml` validado; `.spack-env/` presente) |
| Lock | `spack.lock` gerado em 2026-12-14 11:54 (39404 bytes; versionável) |
| Concretização/instalação | 1 root spec `python@3.11.7`; 29 pacotes reutilizados; 0 compilados |

## 7. Especificações do ambiente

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

Manifesto validado com `yaml.safe_load` e `spack -e . find` (1 root spec `python@3.11.7`, exit 0). Sem chave `variants` (causava erro de schema) e sem prefixos placeholder.

## 8. Pacotes solicitados

| Pacote | Motivo | Origem do pedido | Situação |
|---|---|---|---|
| python@3.11.7 | Base do ambiente ML/venv | memorial.md / requirements.txt | Já instalado na árvore do usuário; spec fixada |
| CUDA/cuDNN | GPU | memorial.md (opcional via toolkit) | Não declarados; runtime CUDA vem do wheel `torch==2.3.0+cu118` |
| gcc@8.5.0 | Compilador | CLUSTER-INVENTORY.md | Compilador registrado no Spack |

## 9. Pacotes instalados (árvore do usuário, reutilizáveis)

| Pacote | Versão | Prefixo | Status |
|---|---|---|---|
| python | 3.11.7 | `/home/william.vianna/spack/linux-rocky8-zen/gcc-8.5.0/python-3.11.7-d2ytb5rtbatrzqxpdhknikmfepzoaa6f` | JÁ INSTALADO |
| cuda | 11.8.0 | `.../cuda-11.8.0-umytisc7hrce4ystsvplkbkd3olbudoi` | JÁ INSTALADO (não é spec) |
| cudnn | 8.9.7.29-11 | `.../cudnn-8.9.7.29-11-6s5cbb2ky2u6kotumun7abh654j3re6q` | JÁ INSTALADO (não é spec) |
| openblas / openmpi | 0.3.26 / 5.0.3 | árvore do usuário | JÁ INSTALADOS (não são specs) |
| py-pip/py-setuptools/py-wheel | 23.0-23.1.2 / 57-69 / 0.41.2 | árvore do usuário | JÁ INSTALADOS |

## 10. Pacotes externos reutilizados

Nenhum externo declarado em `spack.yaml` (sem prefixos placeholder). Decisão ADR-001: runtime CUDA via wheel do PyTorch; compatibilidade verificada no job 27589 (driver 550.54.14 / CUDA 12.4 com runtime 11.8).

## 11. Versões e dependências relevantes

- Driver NVIDIA: **550.54.14** (CUDA 12.4) verificado no nó GPU no job 27589; GPU NVIDIA A2 15356 MiB; `nvidia-smi` não funciona no login mgt1
- CUDA Toolkit: 11.8.0 (árvore do usuário; não exigido em runtime pelo wheel)
- cuDNN: 8.9.7 (árvore do usuário; não exigido em runtime pelo wheel)
- Compilador: gcc 8.5.0 (sistema)
- Python: 3.11.7 (árvore do usuário; sem módulo pip, mas `ensurepip` 23.2.1 disponível para o venv)
- PyTorch: 2.3.0+cu118 (via pip no venv)
- Transformers: 4.41.0 (via pip)
- PEFT: 0.11.1 (via pip)
- Slurm: 23.11.8; partições `cpu` e `gpu`

## 12. Arquivos criados

- `hpc-finetuning-bert/` — diretório raiz do projeto
- `data/train.jsonl`, `validation.jsonl`, `test.jsonl` — datasets (120 amostras = 40/40/40; 10 por classe; 4 classes)
- `src/train.py` — treinamento single-GPU
- `src/train_ddp.py` — treinamento multi-GPU (DDP)
- `src/evaluate.py` — avaliação comparativa + matrizes de confusão
- `src/predict.py` — inferência interativa/batch
- `scripts/check_gpu.sh` — verificação GPU/CUDA/PyTorch
- `scripts/prepare_environment.sh` — setup Spack + venv + pip
- `scripts/run_training.sh` — execução local rápida
- `slurm/finetuning_a2.slurm` — job 1 GPU (revisado: set -Eeuo pipefail, Spack por diretório, checagem GPU)
- `slurm/finetuning_2gpu.slurm` — job 2 GPUs DDP (revisado: torchrun + Trainer nativo)
- `slurm/finetuning_cpu.slurm` — **novo** job fallback na partição `cpu`
- `spack.yaml` — especificação do ambiente Spack (revisado: mínimo `python@3.11.7`)
- `requirements.txt` — dependências Python (pip; revisado `--extra-index-url`)
- `README.md` — documentação do projeto (revisada, sem resultados inventados)
- `../README.md` — **novo** README da raiz do workspace
- `../images/` — diagramas SVG de arquitetura e fluxo HPC + matrizes de confusão PNG (original e adaptada)
- `spack.lock` — lock da concretização (39404 bytes)
- `results/` — métricas reais, matrizes e logs dos jobs 27586-27589
- `models/bertimbau-lora/` — adaptador LoRA treinado (job 27589)
- `.gitignore` (raiz e projeto) — revisado: `spack.lock` versionável; `.gitkeep` em `results/` e `models/`
- `results/.gitkeep`, `models/.gitkeep` — preservam diretórios no git
- `LICENSE` — MIT
- `CLUSTER-INVENTORY.md` — inventário do cluster
- `PROJECT-STATUS.md` — estado do projeto (Desired/Observed/Plan)
- `INSTALLATION-LOG.md` — log de operações
- `VALIDATION-REPORT.md` — relatório de validação
- `HANDOFF.md` — este arquivo

## 13. Arquivos modificados

- `spack.yaml` (corrigido: sem `variants`; spec mínimo `python@3.11.7`)
- `src/train.py` (CPU/GPU, caminhos absolutos, hiperparâmetros por ambiente, `BERTIMBAU_MODEL_PATH`)
- `src/train_ddp.py` (wrapper DDP nativo do Trainer)
- `src/evaluate.py` (CPU/GPU, TrainingArguments, checagem de adaptador, `BERTIMBAU_MODEL_PATH`)
- `src/predict.py` (caminhos absolutos, `BERTIMBAU_MODEL_PATH`)
- `scripts/prepare_environment.sh`, `scripts/check_gpu.sh`, `scripts/run_training.sh`
- `slurm/finetuning_a2.slurm`, `slurm/finetuning_2gpu.slurm`, `slurm/finetuning_cpu.slurm` (offline HF + modelo local)
- `requirements.txt`, `.gitignore` (raiz e projeto), `results/.gitkeep`, `models/.gitkeep`
- documentação Spack e READMEs

## 14. Comandos executados (que mudaram estado)

```bash
# 2026-12-14 11:23 — inventário (sem alteração de estado)
bash .agents/skills/spack-hpc-environment/scripts/inspect-hpc.sh
bash .agents/skills/spack-hpc-environment/scripts/inspect-spack.sh

# 2026-12-14 11:30-11:35 — criação estrutura e validação
mkdir -p hpc-finetuning-bert/{data,src,scripts,slurm,results,models}
# ... criação de todos os arquivos via editor ...
python3 -m py_compile src/train.py src/train_ddp.py src/evaluate.py src/predict.py
bash -n scripts/check_gpu.sh scripts/prepare_environment.sh scripts/run_training.sh slurm/finetuning_a2.slurm slurm/finetuning_2gpu.slurm
chmod +x scripts/*.sh slurm/*.slurm

# 2026-12-14 11:45-11:50 — revisão (validação somente leitura; sem install/submissão)
spack python -c "import yaml; yaml.safe_load(open('spack.yaml'))"
spack -e . find
python3 -m py_compile src/train.py src/train_ddp.py src/evaluate.py src/predict.py
bash -n scripts/check_gpu.sh scripts/prepare_environment.sh scripts/run_training.sh slurm/finetuning_a2.slurm slurm/finetuning_2gpu.slurm slurm/finetuning_cpu.slurm
validate-sbatch.sh --workdir . --partition gpu --partition cpu slurm/*.slurm
sinfo; scontrol show node pedro-alvares-cabral; scontrol show partition gpu; squeue
spack find --format="{name} {version} {prefix}" cuda cudnn cutensor python openblas openmpi
```

## 15. Aprovações recebidas

| Gate | Data | Escopo | Decisão |
|---|---|---|---|
| A1 | 2026-12-14 | Estratégia de ambiente revisada (`python@3.11.7`; runtime CUDA via wheel) | APROVADO |
| A2 | 2026-12-14 11:54 | spack.yaml final + `spack -e . concretize` | APROVADO e executado |
| A3 | 2026-12-14 11:54-12:00 | `spack -e . install` + venv + pip install | APROVADO e executado |
| A4 | 2026-12-14 12:00-12:06 | Submissão de job Slurm e validação (job 27589) | APROVADO e executado |

Autorização do usuário (2026-12-14): "continue com as próximas etapas. está autorizado a seguir com o necessário para finaliar a implementação, testes, documentos e outros do projeto." Geração/alteração de jobs autorizada previamente.

## 16. Testes realizados

| ID | Teste | Comando | Data | Resultado |
|---|---|---|---|---|
| T-001 | Sintaxe Python (pós-revisão) | `python3 -m py_compile src/*.py` | 2026-12-14 11:48 | APROVADO |
| T-002 | Sintaxe Shell (pós-revisão) | `bash -n scripts/*.sh slurm/*.slurm` | 2026-12-14 11:48 | APROVADO |
| T-003 | Estrutura de arquivos | `find hpc-finetuning-bert -type f \| sort` | 2026-12-14 11:48 | APROVADO |
| T-004 | Dados JSONL | script Python de contagem | 2026-12-14 11:47 | APROVADO (120 = 40/40/40; 10/classe) |
| T-005 | Manifesto Spack | `yaml.safe_load` + `spack -e . find` | 2026-12-14 11:46 | APROVADO |
| T-006 | Validação estática jobs | `validate-sbatch.sh` | 2026-12-14 11:49 | APROVADO COM RESSALVA (GRES conferido em `scontrol`) |
| T-007 | Estado Slurm/GPU (leitura) | `sinfo`, `scontrol`, `squeue` | 2026-12-14 11:49 | APROVADO (gpu UP, 1 GPU livre) |
| T-017 | SVGs/links/gitignore | `xml.etree.ElementTree`, `test -f`, `git check-ignore -q` | 2026-12-14 11:52 | APROVADO |
| T-008 | Driver GPU/PyTorch CUDA | `nvidia-smi` + `python -c` no job 27589 | 2026-12-14 12:05 | APROVADO (A2 15.6GB; driver 550.54.14; CUDA True) |
| T-009/T-010 | Concretização/instalação Spack | `spack -e . concretize` / `install` | 2026-12-14 11:54 | APROVADO (29 pacotes, lock 39404 bytes) |
| T-011 | Venv/pip/pré-cache | `scripts/prepare_environment.sh` | 2026-12-14 12:00 | APROVADO (exit 0) |
| T-012 | Treinamento 1 GPU | job 27589 (`finetuning_a2.slurm`) | 2026-12-14 12:05 | APROVADO (COMPLETED, 22s; loss 0.6568) |
| T-013 | Treinamento 2 GPUs DDP | `sbatch slurm/finetuning_2gpu.slurm` | — | NÃO EXECUTADO (1 GPU ocupada no nó) |
| T-014 | Treinamento CPU fallback | `sbatch slurm/finetuning_cpu.slurm` | — | NÃO EXECUTADO (GPU disponível) |
| T-015 | Avaliação comparativa | `evaluate.py` no job 27589 | 2026-12-14 12:05 | APROVADO (0.725/0.730 vs 0.250/0.100) |
| T-016 | Inferência | `predict.py` 3 textos (CPU) | 2026-12-14 12:06 | APROVADO (3/3 corretos) |
| T-018 | Offline local load | proxy inválido + snapshot local | 2026-12-14 12:04 | APROVADO |

## 17. Resultados

Validação estática e operacional: **APROVADO** (16 aprovados + 2 não executados com justificativa, em 18 testes; ver `VALIDATION-REPORT.md`)
Resultados medidos (job 27589):
- Original (teste): acurácia 0.2500, F1-macro 0.1000
- LoRA (teste): acurácia 0.7250, F1-macro 0.7303, precisão 0.7688, recall 0.7250
- Δ: acurácia +0.4750, F1-macro +0.6303
- Melhor validação: F1-macro 0.8466 (época 19)
- Treino: 7.70s, 129.9 amostras/s, 297.988 parâmetros treináveis (0.2728%)
- Inferência (3 textos): HARDWARE 76.5%, REDE 85.3%, INFRAESTRUTURA 93.1%

Ver `VALIDATION-REPORT.md` para detalhes.

## 18. Problemas encontrados

| ID | Problema | Sintoma | Causa | Estado |
|---|---|---|---|---|
| P-001 | nvidia-smi falha no nó de login | Driver não acessível no mgt1 | Driver não carregado/visível no login node | ABERTO (mitigado: checagem no job + fallback CPU) |
| P-002 | Dataset didático pequeno | 120 amostras (40/40/40) | Projeto didático, não produção | ACEITO |
| P-003 | `spack.yaml` inválido | `variants was unexpected` | Chave inexistente no schema Spack 0.23 | RESOLVIDO (seção removida) |
| P-004 | Prefixos externos fictícios `<hash>` nos docs | Externos em `/opt/software` inexistentes | Docs desatualizados; pacotes estão na árvore do usuário | RESOLVIDO (inventário reconferido) |
| P-005 | Nós de cálculo sem internet | Job 27586 travado em retries; 27587 falhou com ConnectionError | Transformers 4.41 chama `has_file()` via HTTP mesmo offline | RESOLVIDO (`BERTIMBAU_MODEL_PATH` + `HF_HUB_OFFLINE=1`) |
| P-006 | Hiperparâmetros do memorial colapsaram | Job 27588 F1-macro 0.083 (25 passos) | Dataset de 40 amostras | RESOLVIDO (25 épocas, lr 5e-4, warmup 0.1 — job 27589) |

## 19. Soluções adotadas

- **Python 3.11.7 reutilizado da árvore do usuário**: sem compilação; venv criado via `ensurepip` (pip embutido)
- **Runtime CUDA via wheel `torch==2.3.0+cu118`**: toolkit/cuDNN não declarados no Spack; driver do nó validado no job GPU
- **PyTorch/ML via pip em venv**: Spack cuida apenas da base Python
- **Não declarar openblas/openmpi**: wheel do PyTorch traz BLAS; DDP usa NCCL (GPU) / Gloo (CPU)
- **DDP nativo do Trainer via torchrun**: `src/train_ddp.py` delega para `src/train.py`; evita sampler/DDP manual e corrida no save
- **Fallback CPU**: `src/train.py` e `src/evaluate.py` detectam CUDA automaticamente; `slurm/finetuning_cpu.slurm` usa partição `cpu`
- **Modelo offline nos nós de cálculo**: jobs exportam `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` e `BERTIMBAU_MODEL_PATH` (snapshot local do cache HF no NFS); contorna `has_file()` do Transformers 4.41
- **Hiperparâmetros ajustáveis**: `TRAIN_EPOCHS=25`, `TRAIN_LEARNING_RATE=5e-4`, `TRAIN_BATCH_SIZE=8`, warmup 0.1 (o padrão 5 épocas/2e-4 colapsou em 40 amostras)

## 20. Pendências

| ID | Pendência | Tipo | Depende de |
|---|---|---|---|
| PEND-001 | Treinamento 2 GPUs DDP (T-013) | NÃO EXECUTADO | 2 GPUs livres no nó único `pedro-alvares-cabral` |
| PEND-002 | Treinamento CPU fallback (T-014) | NÃO EXECUTADO | Opcional; GPU estava disponível |
| PEND-003 | Monitoramento contínuo de GPU (VRAM/utilização) | NÃO COLETADO | Treino dura ~8s; coletar em job com dataset maior |
| PEND-004 | Dataset maior para generalização | PENDENTE | Expandir de 120 para centenas/milhares de amostras |
| PEND-005 | Limpeza de checkpoints antigos | OPCIONAL | `results/checkpoints/` tem 25 checkpoints |

## 21. Restrições ativas

- Não usar `sudo`; não escrever em `/opt/software/spack`
- Não alterar driver, CUDA institucional, Slurm, NFS
- Concretizar apenas no nó de login (mgt1); versionar `spack.lock`
- Não rodar `spack spec`/`concretize`/`install` em nó de cálculo
- CUDA externo não entra na view — resolver prefixo via `spack.lock`
- Dataset didático — métricas não generalizam para produção

## 22. Próximas ações recomendadas

1. **Opcional — 2 GPUs**: verificar `squeue -p gpu` e, com 2 GPUs livres, submeter `sbatch slurm/finetuning_2gpu.slurm`
2. **Opcional — CPU fallback**: `sbatch slurm/finetuning_cpu.slurm` (partição `cpu`; 16 CPUs, 32G, 2h)
3. **Monitoramento de GPU**: adicionar `nvidia-smi --query-gpu=... --format=csv -l 1 > results/gpu-monitor-${SLURM_JOB_ID}.csv &` em execução com dataset maior
4. **Dataset**: expandir `data/*.jsonl` mantendo estratificação 70/15/15 (memorial) e reavaliar
5. Reexecutar `src/evaluate.py`/`src/predict.py` após novo treino e atualizar `VALIDATION-REPORT.md`/READMEs
6. Conferir estado dinâmico: `squeue -u "$USER"`, `sinfo`, `spack -e . find`

## Desvios

| ID | Descrição | Causa | Impacto | Resolução |
|---|---|---|---|---|
| SPEC_DEVIATION-001 | spack.yaml usava hashes placeholder `<hash>` | Docs assumiam externos em `/opt/software` | Concretização falharia | **RESOLVIDO**: externos removidos; Python 3.11.7 real da árvore do usuário; `spack.yaml` validado |
| SPEC_DEVIATION-002 | Plano original declarava `cuda@11.8.0` e compilava Python 3.11 | Inventário mostrou Python 3.11.7 já instalado e wheel do PyTorch traz runtime CUDA | Ambiente menor que o previsto (menos build) | **RESOLVIDO**: ADR-001/ADR-002 atualizados; specs mínimas `python@3.11.7` |
| SPEC_DEVIATION-003 | README tinha métricas de treino/aprovação não executadas e divisão 80/17/17 | Texto gerado antes da execução | Informação incorreta | **RESOLVIDO**: README revisado com métricas reais do job 27589 |
| SPEC_DEVIATION-004 | Hiperparâmetros padrão do memorial (5 épocas, lr 2e-4) colapsaram com 40 amostras | Apenas 25 passos de otimização (job 27588, F1 0.083) | Resultado do adaptador inviável | **RESOLVIDO**: defaults 25 épocas / 5e-4 / warmup 0.1, sobrescrevíveis via `TRAIN_*`; job 27589 F1 0.730 |
| SPEC_DEVIATION-005 | Nós de cálculo sem internet quebraram `from_pretrained` | Transformers 4.41 `has_file()` faz HTTP HEAD mesmo offline | Jobs 27586/27587 falharam | **RESOLVIDO**: snapshot local via `BERTIMBAU_MODEL_PATH` + `HF_HUB_OFFLINE=1`; validado offline |

## Verificação para quem retoma

```bash
cd /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
squeue -u "$USER"
sinfo -o "%P %a %t %N %G"
source /opt/software/spack/share/spack/setup-env.sh
spack -e . find
ls -la
cat PROJECT-STATUS.md | head -50
```

Não confie neste documento para estado dinâmico: reconfirme antes de agir.