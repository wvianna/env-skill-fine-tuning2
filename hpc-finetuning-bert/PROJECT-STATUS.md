# PROJECT-STATUS — hpc-finetuning-bert

> Atualizado em: 2026-12-14 12:06 (conclusão) · Sessão/agente: execução dos testes
> Nível de reprodutibilidade declarado: R2 (outra infraestrutura com GPU NVIDIA Ampere + Slurm + Spack)

## 1. Objetivo original (Desired State)

Fine-tuning do modelo BERTimbau Base (`neuralmind/bert-base-portuguese-cased`) com LoRA (Low-Rank Adaptation) para classificação de solicitações técnicas em português (4 classes: HARDWARE, SOFTWARE, REDE, INFRAESTRUTURA), executado em HPC com GPUs NVIDIA A2 gerenciado por Slurm, com ambiente reprodutível via Spack.

| Requisito | ID | Origem | Aceitação | Status |
|---|---|---|---|---|
| Ambiente Python 3.11 com PyTorch 2.3.0+cu118 | FR-001 | memorial.md | `python -c "import torch; print(torch.cuda.is_available())"` retorna True em GPU ou False em CPU (fallback) | ✅ Cumprido (CUDA True no job GPU; venv exit 0) |
| Modelo BERTimbau carregado e adaptado com LoRA (r=8, α=16) | FR-002 | memorial.md | Treinamento completa sem erro | ✅ Cumprido (job 27589; 25 épocas; F1 teste 0.730) |
| Treinamento single-GPU (1× A2) via Slurm | FR-003 | memorial.md | Job `finetuning_a2.slurm` completa com exit code 0 | ✅ Cumprido (job 27589 COMPLETED, exit 0, 22s) |
| Treinamento multi-GPU (2× A2) via DDP + Slurm | FR-004 | memorial.md | Job `finetuning_2gpu.slurm` completa com exit code 0 | ⚠️ Preparado; NÃO EXECUTADO (1 GPU livre no nó) |
| Avaliação comparativa Original vs LoRA | FR-005 | memorial.md | `evaluate.py` gera métricas e matrizes de confusão | ✅ Cumprido (0.725/0.730 vs 0.250/0.100) |
| Inferência interativa e batch | FR-006 | memorial.md | `predict.py` classifica textos novos | ✅ Cumprido (3/3 textos corretos, CPU) |
| Fallback em CPU quando GPU indisponível | FR-007 | Pedido do usuário (2026-12-14) | Job `finetuning_cpu.slurm` na partição `cpu` e código usa CPU sem erro | ✅ Código validado em CPU (inferência); job CPU validado estaticamente; NÃO EXECUTADO (GPU disponível) |
| Ambiente Spack reprodutível (spack.yaml + spack.lock) | NFR-001 | memorial.md | `spack -e . concretize` gera lock consistente | ✅ Cumprido (`spack.lock` 39404 bytes; 29 pacotes) |
| Reutilizar instalações existentes da árvore do usuário | NFR-002 | CLUSTER-INVENTORY.md | `spack.yaml` mínimo com versão fixada; sem compilação redundante | ✅ Cumprido (0 compilações; python@3.11.7 reusado) |
| Execução em partição `gpu` com GRES `gpu:1`/`gpu:2`; fallback `cpu` | NFR-003 | CLUSTER-INVENTORY.md | Jobs Slurm alocam GPUs corretamente; job CPU disponível | ✅ Cumprido para 1 GPU (gres/gpu:1); 2 GPUs/JOB CPU preparados |

Dataset didático: 120 amostras (40 treino / 40 validação / 40 teste; 10 por classe em cada conjunto, formato JSONL)
Linguagens: Python 3.11
Bibliotecas: PyTorch 2.3, Transformers 4.41, PEFT 0.11, Accelerate 0.31, scikit-learn, NumPy, Matplotlib, Seaborn
Paralelismo: Single-GPU (CUDA), Multi-GPU (DDP + NCCL), fallback CPU
Escala: 1 nó (partição `gpu` ou `cpu`), 1 ou 2 GPUs
Reprodutibilidade exigida: R2 (outra infraestrutura com GPU NVIDIA Ampere + Slurm + Spack)

## 2. Estado observado (Observed State)

Resumo do `CLUSTER-INVENTORY.md`:

- SO/kernel: Rocky Linux 8.9, kernel 4.18.0-513.5.1.el8_9.x86_64
- CPU/memória: AMD EPYC 7302 (2×16 cores, 64 threads), 251 GiB RAM, NUMA 2 nós, AVX2/FMA (sem AVX-512)
- GPU/driver: 1 nó GPU (pedro-alvares-cabral) com 2× NVIDIA A2 16GB; partição `gpu` UP e nó MIXED em 2026-12-14 11:49 (1 GPU alocada, 1 livre); driver não visível no login mgt1
- Scheduler: Slurm 23.11.8, partições `cpu` (bartolomeu-dias, vasco-da-gama) e `gpu` (pedro-alvares-cabral, GRES gpu:2), tempo default 1 dia, exclusivo
- Spack: 0.23.1, raiz institucional `/opt/software/spack` (somente leitura), install_tree usuário `/home/william.vianna/spack` com projeção `{hash}` completo, compilador gcc@8.5.0
- Pacotes já instalados na árvore do usuário: python@3.11.7, cuda@11.8.0, cudnn 8.8/8.9, cutensor 2.0.1.2, openblas 0.3.26, openmpi 5.0.3, py-pip/py-setuptools/py-wheel
- Rede: login mgt1 acessa Hugging Face (HTTP 307); **nós de cálculo NÃO têm internet** (verificado no job 27586: `[Errno 101] Network is unreachable`)
- Driver GPU verificado no nó GPU (job 27586/27589): NVIDIA 550.54.14, CUDA 12.4, GPU A2 15356 MiB; PyTorch 2.3.0+cu118 `CUDA disponível: True`
- Restrições: sem sudo, sem escrita na instalação institucional, concretizar apenas no login, versionar spack.lock

## 3. Reconciliação

| Necessidade | Já existe? | Ação | Justificativa | Aprovação |
|---|---|---|---|---|
| Python 3.11.7 | Sim — árvore do usuário (`python-3.11.7-d2ytb5rtbatrzqxpdhknikmfepzoaa6f`) | Reutilizar (`specs: python@3.11.7`) | Já instalado e compatível; evita compilação | A2 |
| PyTorch 2.3.0+cu118 | Não | Instalar via pip em venv | Wheel traz runtime CUDA 11.8; não exige toolkit CUDA no job | A3 |
| CUDA 11.8.0 | Sim — árvore do usuário (`cuda-11.8.0-umytisc7hrce4ystsvplkbkd3olbudoi`) | Não declarar como spec | Runtime vem do wheel do PyTorch; toolkit só seria necessário para compilar código CUDA | — |
| cuDNN 8.9.7.29-11 | Sim — árvore do usuário (`cudnn-8.9.7.29-11-6s5cbb2ky2u6kotumun7abh654j3re6q`) | Não declarar como spec | Runtime cuDNN vem do wheel do PyTorch | — |
| gcc 8.5.0 | Sim (sistema `/usr`) | Usar compilador registrado | Único compilador registrado no Spack | — |
| openblas 0.3.26 | Sim — árvore do usuário (2 builds) | Não declarar | Wheel do PyTorch traz BLAS próprio; evita conflito | — |
| openmpi 5.0.3 | Sim — árvore do usuário | Não declarar | DDP usa NCCL (GPU) ou Gloo (CPU); MPI não é necessário | — |
| CPU fallback | Sim — partição `cpu` (2 nós, 64 CPUs cada) | Criar `slurm/finetuning_cpu.slurm` + suporte a CPU no código | Garante execução quando GPU/driver estiverem indisponíveis | A4 |

Ordem aplicada: reutilizar → externo → build cache → compilar o mínimo. Nada precisou ser compilado.

Resultado da execução: `spack -e . concretize` (exit 0) + `spack -e . install` (exit 0, 29 pacotes reutilizados, 0 compilados) em 2026-12-14 11:54; `.venv` criado e `pip install -r requirements.txt` concluído em 12:00.

## 4. Ambiente proposto (revisado)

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

- Validação do manifesto: `yaml.safe_load` OK e `spack -e . find` lista 1 root spec (`python@3.11.7`) sem erro de schema (2026-12-14).
- View: `./.spack-env/view` (ativada via `spack env activate --dir .`)
- Compilador: `gcc@8.5.0` (sistema)
- Projeção: padrão global do usuário (`{hash}` completo); Python 3.11.7 já presente deve ser reutilizado na concretização.
- `spack.lock`: **GERADO** em 2026-12-14 11:54 (39404 bytes; versionável conforme `.gitignore`).

## 5. Decisões técnicas

| ID | Decisão | Alternativas | Consequência |
|---|---|---|---|
| ADR-001 | Runtime CUDA via wheel `torch==2.3.0+cu118`; CUDA/cuDNN não entram no `spack.yaml` | Declarar CUDA/cuDNN como externos ou compilar | Simplicidade; compatibilidade verificada no job 27589 (driver 550.54.14 / CUDA 12.4; fallback CPU disponível) |
| ADR-002 | Reutilizar `python@3.11.7` já instalado na árvore do usuário | Compilar outra versão no install_tree | Sem compilação; spec fixada em `spack.yaml`; preserva reprodutibilidade |
| ADR-003 | PyTorch/Transformers/PEFT via pip em venv | Empacotar tudo no Spack | Ecossistema ML muda rápido; pip no venv é padrão da comunidade; Spack cuida da base Python |
| ADR-004 | Não declarar openblas/openmpi | Declarar e compilar | Wheel do PyTorch traz BLAS; DDP usa NCCL (GPU) / Gloo (CPU); reduz complexidade |
| ADR-005 | Concretizar apenas no nó de login (mgt1) | Concretizar em qualquer nó | Nó de cálculo pode não ter internet; lock versionado garante reprodutibilidade |
| ADR-006 | Fallback CPU na partição `cpu` (`slurm/finetuning_cpu.slurm`) | Só GPU | Permite concluir o experimento se GPU/driver estiverem indisponíveis; código detecta dispositivo automaticamente |
| ADR-007 | DDP via `torchrun` + Trainer nativo (`src/train_ddp.py` delega a `src/train.py`) | DDP manual com `DistributedDataParallel` | Treinador HF gerencia sampler, backend (NCCL/Gloo) e sincronização; evita APIs inexistentes e corrida no save |
| ADR-008 | Jobs carregam o modelo do snapshot local (`BERTIMBAU_MODEL_PATH`) com `HF_HUB_OFFLINE=1` | Baixar no job (sem internet) | Evita `has_file()`/HTTP do Transformers 4.41; funciona offline no nó de cálculo |
| ADR-009 | Defaults de treino ajustados para 25 épocas, lr 5e-4, warmup 0.1 (sobrescrevíveis por `TRAIN_*`) | Manter 5 épocas/lr 2e-4 do memorial | Com 40 amostras o padrão gera 25 passos e colapsa a classe (job 27588); ajuste possibilita aprendizado real (job 27589) |

## 6. Estado atual

| Item | Status |
|---|---|
| Inventário | CONCLUÍDO (`CLUSTER-INVENTORY.md`, revisado 11:49; GPU/driver validados 12:00) |
| Plano aprovado | CONCLUÍDO (usuário autorizou seguir; gates A1-A4 registrados em `INSTALLATION-LOG.md`) |
| `spack.yaml` | CONCLUÍDO e validado |
| Ambiente concretizado | CONCLUÍDO em 2026-12-14 11:54 (`spack.lock` 39404 bytes; 1 root spec `python@3.11.7`) |
| Pacotes instalados | CONCLUÍDO em 2026-12-14 11:54 (`spack -e . install`: exit 0, 29 pacotes reutilizados) |
| Venv + pip + pré-cache | CONCLUÍDO em 2026-12-14 12:00 (`scripts/prepare_environment.sh`, exit 0; `.venv` ~7.6 GB) |
| Build da aplicação | CONCLUÍDO e revisado (CPU/GPU, DDP, paths, jobs GPU+CPU; cache offline no Slurm) |
| Validação estática | CONCLUÍDO (py_compile, bash -n, validate-sbatch, YAML/schema Spack, dados 120 amostras, SVGs) |
| Validação operacional | CONCLUÍDA para 1 GPU: GPU A2 validada, treino/avaliação no job 27589, inferência 3/3; 2 GPUs e job CPU preparados/NÃO EXECUTADOS |
| Resultados | CONCLUÍDOS (teste): original acc 0.2500/F1 0.1000; LoRA acc 0.7250/F1 0.7303; validação máx F1 0.8466 (época 19); treino 7.70s |
| Documentação/handoff | CONCLUÍDA (READMEs, imagens, relatórios e HANDOFF atualizados com evidências reais) |

## 7. Problemas e riscos

| ID | Descrição | Impacto | Mitigação | Status |
|---|---|---|---|---|
| RISK-001 | Driver GPU não visível no nó de login | nvidia-smi falha no mgt1 | Validado no nó GPU: driver 550.54.14/CUDA 12.4 compatível com runtime 11.8 | RESOLVIDO |
| RISK-002 | Nó GPU único (pedro-alvares-cabral) compartilhado | Concorrência; 1 GPU ocupada por outro job durante a execução | Jobs 2 GPUs não executados; fallback CPU disponível | ABERTO (operacional) |
| RISK-003 | Nós de cálculo sem internet | Jobs falharam ao tentar HF Hub (27586/27587) | Cache HF no NFS + `BERTIMBAU_MODEL_PATH` + `HF_HUB_OFFLINE=1` nos jobs | RESOLVIDO |
| RISK-004 | Dataset didático pequeno (120 amostras: 40/40/40) | Métricas não generalizam; resultado de teste 72.5% | Documentada limitação; foco em validar pipeline | ACEITO |
| RISK-005 | Python 3.11.7 do Spack sem módulo `pip` | `pip install` direto falharia | `ensurepip` 23.2.1; venv criado com pip embutido | RESOLVIDO |
| RISK-006 | Hiperparâmetros do memorial colapsaram em 40 amostras | F1 0.083 no job 27588 | Defaults ajustados (25 épocas, lr 5e-4) e sobrescrevíveis | RESOLVIDO |

## 8. Próximas etapas (opcionais / pendências)

1. Executar `sbatch slurm/finetuning_2gpu.slurm` quando 2 GPUs estiverem livres no nó `pedro-alvares-cabral` (T-013)
2. Opcionalmente executar `sbatch slurm/finetuning_cpu.slurm` para exercitar o fallback CPU (T-014)
3. Coletar utilização/VRAM da GPU com `nvidia-smi` em loop no job (o treino atual dura ~8s)
4. Expandir o dataset (centenas/milhares de amostras por classe) para métricas significativas
5. Remover/rotacionar checkpoints antigos em `results/checkpoints/` (25 checkpoints do job 27589)

## 9. Aprovações recebidas

| Gate | Data | Escopo | Decisão |
|---|---|---|---|
| A1 | 2026-12-14 | Estratégia de ambiente (python@3.11.7 + runtime CUDA via wheel) | APROVADO |
| A2 | 2026-12-14 11:54 | spack.yaml + `spack -e . concretize` | APROVADO e executado |
| A3 | 2026-12-14 11:54-12:00 | `spack -e . install` + venv + pip | APROVADO e executado |
| A4 | 2026-12-14 12:00-12:06 | Job Slurm validação + métricas (job 27589) | APROVADO e executado |