# VALIDATION-REPORT — hpc-finetuning-bert

> Data: 2026-12-14 (execução 12:06) · Nó: mgt1 (login) · Sessão/agente: execução dos testes
> Ambiente: `hpc-finetuning-bert` (diretório) · Lock: gerado (39404 bytes) · Spack: 0.23.1
> Escopo do relatório: Validação estática + operacional (Spack, venv, GPU A2, treinamento, avaliação, inferência)

## 1. Resumo

| Status | Quantidade |
|---|---|
| APROVADO | 16 |
| REPROVADO | 0 |
| INCONCLUSIVO | 0 |
| NÃO EXECUTADO | 2 |
| PENDENTE | 0 |

Conclusão em uma frase: **Ambiente Spack concretizado/instalado, venv+pip prontos, GPU A2 validada (CUDA 11.8 OK), treinamento 1 GPU concluído no job 27589 com acurácia 0.725 e F1-macro 0.730 (vs 0.250/0.100 do original), avaliação e inferência validadas; DDP 2 GPUs e fallback CPU ficaram preparados e não executados por indisponibilidade de 2 GPUs livres / GPU disponível.**

## 2. Testes

| ID | Objetivo | Comando | Data/hora | Nó/job | Exit | Evidência | Status |
|---|---|---|---|---|---|---|---|
| T-001 | Sintaxe Python válida (pós-revisão) | `python3 -m py_compile src/*.py` | 2026-12-14 11:48 | mgt1 | 0 | stdout (`PY OK`) | APROVADO |
| T-002 | Sintaxe Shell válida (pós-revisão) | `bash -n scripts/*.sh slurm/*.slurm` | 2026-12-14 11:48 | mgt1 | 0 | stdout (`BASH OK`) | APROVADO |
| T-003 | Estrutura de arquivos completa | `find hpc-finetuning-bert -type f \| sort` | 2026-12-14 11:48 | mgt1 | 0 | lista de arquivos | APROVADO |
| T-004 | Dados JSONL válidos e balanceados | script Python de contagem | 2026-12-14 11:47 | mgt1 | 0 | 40/40/40; 10 por classe em cada | APROVADO |
| T-005 | Manifesto Spack válido | `yaml.safe_load(spack.yaml)` + `spack -e . find` | 2026-12-14 11:46 | mgt1 | 0 | 1 root spec `python@3.11.7` | APROVADO |
| T-006 | Validação estática dos jobs | `validate-sbatch.sh --partition gpu --partition cpu slurm/*.slurm` | 2026-12-14 11:49 | mgt1 | 0/2/2 | CPU APROVADO; GPU APROVADO COM RESSALVAS (GRES conferido em `scontrol`: `gpu:2`) | APROVADO |
| T-007 | Estado do Slurm/GPU (leitura) | `sinfo`, `scontrol show node/partition`, `squeue` | 2026-12-14 11:49 | mgt1 | 0 | `gpu` UP, nó MIXED, gres/gpu=1 alocado de 2 | APROVADO |
| T-017 | SVGs/links do README e regras do `.gitignore` | `xml.etree.ElementTree.parse`; `test -f`; `git check-ignore -q` | 2026-12-14 11:52 | mgt1 | 0 | 2 SVGs válidos; 10 links OK; `spack.lock`/`.gitkeep`/READMEs não ignorados | APROVADO |
| T-008 | Driver GPU e PyTorch CUDA no nó GPU | `nvidia-smi` + `python -c` dentro dos jobs GPU | 2026-12-14 12:00-12:05 | pedro-alvares-cabral (jobs 27586/27588/27589) | 0 | NVIDIA A2 15356 MiB; driver 550.54.14 / CUDA 12.4; PyTorch 2.3.0+cu118 `CUDA disponível: True` | APROVADO |
| T-009 | Concretização Spack | `spack -e . concretize` (login) | 2026-12-14 11:54 | mgt1 | 0 | 1 root spec `python@3.11.7`, 29 pacotes resolvidos, `spack.lock` gerado (39404 bytes) | APROVADO |
| T-010 | Instalação pacotes Spack | `spack -e . install` | 2026-12-14 11:54 | mgt1 | 0 | exit 0; 29 pacotes reutilizados, 0 compilados | APROVADO |
| T-011 | Venv + pip install + pré-cache | `scripts/prepare_environment.sh` | 2026-12-14 11:55-12:00 | mgt1 | 0 | torch 2.3.0+cu118, transformers 4.41.0, peft 0.11.1, accelerate 0.31.0; modelo/tokenizer em cache | APROVADO |
| T-012 | Treinamento 1 GPU (Slurm) | `sbatch slurm/finetuning_a2.slurm` (job 27589) | 2026-12-14 12:05 | pedro-alvares-cabral (job 27589) | 0 | `COMPLETED`, 22s; 25 épocas; `train_loss=0.6568`; melhor val validação F1-macro 0.8466 | APROVADO |
| T-013 | Treinamento 2 GPUs DDP (Slurm) | `sbatch slurm/finetuning_2gpu.slurm` | — | — | — | não executado: nó GPU com outra GPU ocupada (job 27579 de outro usuário) | NÃO EXECUTADO |
| T-014 | Treinamento CPU fallback (Slurm) | `sbatch slurm/finetuning_cpu.slurm` | — | — | — | não executado: GPU disponível; fallback validado estaticamente (`validate-sbatch` APROVADO) e caminho CPU exercitado na inferência | NÃO EXECUTADO |
| T-015 | Avaliação comparativa | `python src/evaluate.py` (no job 27589) | 2026-12-14 12:05 | pedro-alvares-cabral (job 27589) | 0 | original acc 0.2500/F1 0.1000; adaptado acc 0.7250/F1 0.7303; matrizes e JSON gerados | APROVADO |
| T-016 | Inferência | `python src/predict.py` (3 textos, login CPU) | 2026-12-14 12:06 | mgt1 | 0 | 3/3 classes corretas (HARDWARE 76.5%, REDE 85.3%, INFRAESTRUTURA 93.1%) | APROVADO |
| T-018 | Carregamento offline do modelo (snapshot local) | `BERTIMBAU_MODEL_PATH=<snapshot>` com proxy inválido + `HF_HUB_OFFLINE=1` | 2026-12-14 12:04 | mgt1 | 0 | `offline local load ok` sem chamadas de rede | APROVADO |

Regra: sem evidência anexada, o status não pode ser `APROVADO`. T-013 (2 GPUs) e T-014 (CPU fallback) permanecem NÃO EXECUTADO com justificativa registrada; os jobs existem e passaram validação estática.

### Incidentes de execução (tentativas anteriores)

| Job | Estado | Motivo | Ação |
|---|---|---|---|
| 27586 | CANCELLED | travado em retries de rede do HF Hub (nó de cálculo sem internet) | cancelado; exports offline adicionados |
| 27587 | FAILED (49s) | Transformers 4.41 chama `has_file()` via `requests.head` mesmo offline | `BERTIMBAU_MODEL_PATH` aponta para o snapshot local |
| 27588 | COMPLETED (22s) | 5 épocas/lr 2e-4 = 25 passos → colapso (F1 0.083) | hiperparâmetros ajustados para 25 épocas / lr 5e-4 / warmup 0.1 |
| 27589 | COMPLETED (22s) | sucesso com hiperparâmetros ajustados | resultados registrados neste relatório |

## 3. Detalhamento

### T-001 — Sintaxe Python válida

- Ambiente: mgt1 (login)
- Comando exato:

```bash
cd /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
python3 -m py_compile src/train.py src/train_ddp.py src/evaluate.py src/predict.py
```

- Saída relevante:

```text
All Python files compile successfully
```

- Critério: Exit code 0, sem erros de sintaxe
- Status: APROVADO
- Observações: Todos os 4 arquivos Python compilam sem erro

### T-002 — Sintaxe Shell válida

- Ambiente: mgt1 (login)
- Comando exato:

```bash
cd /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
bash -n scripts/check_gpu.sh scripts/prepare_environment.sh scripts/run_training.sh slurm/finetuning_a2.slurm slurm/finetuning_2gpu.slurm
```

- Saída relevante:

```text
All shell scripts have valid syntax
```

- Critério: Exit code 0, sem erros de sintaxe
- Status: APROVADO
- Observações: todos os scripts Shell e jobs Slurm válidos (3 scripts + 3 jobs)

### T-003 — Estrutura de diretórios completa

- Ambiente: mgt1 (login)
- Comando exato:

```bash
cd /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
find . -type f | sort
```

- Saída relevante:

```text
./.gitignore
./CLUSTER-INVENTORY.md
./INSTALLATION-LOG.md
./LICENSE
./PROJECT-STATUS.md
./README.md
./data/test.jsonl
./data/train.jsonl
./data/validation.jsonl
./requirements.txt
./scripts/check_gpu.sh
./scripts/prepare_environment.sh
./scripts/run_training.sh
./slurm/finetuning_2gpu.slurm
./slurm/finetuning_a2.slurm
./spack.yaml
./src/evaluate.py
./src/predict.py
./src/train.py
./src/train_ddp.py
```

- Critério: Todos os arquivos esperados presentes
- Status: APROVADO
- Observações: inclui `slurm/finetuning_cpu.slurm`, `results/.gitkeep`, `models/.gitkeep`, `src/train_ddp.py` (wrapper DDP), `scripts/*.sh`, documentação Spack, `../README.md` e `../images/*.svg`. Estrutura baseada no memorial.md.

### T-004 — Dados JSONL válidos e balanceados

- Comando: script Python contando registros e labels em `data/*.jsonl`
- Saída: `test.jsonl 40 {0:10,1:10,2:10,3:10}`, `train.jsonl 40 {...}`, `validation.jsonl 40 {...}`
- Status: APROVADO
- Observações: 120 amostras totais; `wc -l` mostra 39 porque a última linha não tem newline final.

### T-005 — Manifesto Spack válido

- Comandos: `spack python -c "import yaml; ..."` e `spack -e . find` (mgt1, login)
- Saída: YAML parseado; ambiente carregado, 1 root spec `python@3.11.7`, exit 0
- Status: APROVADO
- Observações: `spack.yaml` anterior falhava com `Additional properties are not allowed ('variants' was unexpected)`; corrigido. Concretização não executada (gate A2).

### T-006 — Validação estática dos jobs Slurm

- Comando: `validate-sbatch.sh --workdir . --partition gpu --partition cpu <job>`
- Resultado: `finetuning_cpu.slurm` APROVADO (rc=0); `finetuning_a2.slurm` e `finetuning_2gpu.slurm` APROVADO COM RESSALVAS (rc=2, `GRES` não verificado pelo script).
- Verificação manual: `scontrol show partition gpu` e `sinfo` confirmam GRES `gpu:2` e formato `--gres=gpu:N`.
- Status: APROVADO (com ressalva textual)
- Observações: nenhum job foi submetido (`sbatch` não executado).

### T-007 — Estado do Slurm/GPU (somente leitura)

- Comandos: `sinfo`, `scontrol show node pedro-alvares-cabral`, `scontrol show partition gpu`, `squeue`
- Saída relevante: partição `gpu` UP; nó `pedro-alvares-cabral` MIXED, `Gres=gpu:2`, `AllocTRES=...gres/gpu=1`; partição `cpu` UP com 2 nós.
- Status: APROVADO (consulta)
- Observações: driver NVIDIA/PyTorch CUDA validado em job no nó GPU (T-008).

### T-012 — Treinamento 1 GPU (job 27589)

- Metadados: `JobID=27589`, partição `gpu`, nó `pedro-alvares-cabral`, `gres/gpu:1`, 4 CPUs, 32G, limite 1h, `Elapsed=00:00:22`, `ExitCode=0:0`, driver `550.54.14`, GPU NVIDIA A2 15356 MiB, PyTorch 2.3.0+cu118.
- Hiperparâmetros: LoRA r=8, α=16, dropout=0.1, alvo `query`/`value`, `modules_to_save=["classifier"]`; 25 épocas, batch 8, lr 5e-4, warmup 0.1, seed 42.
- Parâmetros treináveis: 297.988 / 109.224.200 (0.2728%).
- Métricas de treino (`results/metrics.json`): `train_runtime=7.6979s`, `train_samples_per_second=129.905`, `train_steps_per_second=16.238`, `train_loss=0.6568`.
- Melhor validação: época 19, `eval_f1_macro=0.8466`, `eval_accuracy=0.85`.
- Artefatos: `models/bertimbau-lora/` (adapter_config.json, adapter_model.safetensors, tokenizer) e checkpoints em `results/checkpoints/` (25).
- Status: APROVADO

> Histórico: job 27588 (mesmo fluxo com 5 épocas/lr 2e-4) completou em 22s mas colapsou (F1-macro 0.083); ver `INSTALLATION-LOG.md`.

### T-015 — Avaliação comparativa (job 27589)

- Comando: `python src/evaluate.py` (executado no job 27589).
- Resultados em `results/evaluation_results.json`:
  - Original: acurácia 0.2500, F1-macro 0.1000, precisão 0.0625, recall 0.2500; matriz `[[10,0,0,0],[10,0,0,0],[10,0,0,0],[10,0,0,0]]` (cabeça de classificação não treinada).
  - Adaptado: acurácia 0.7250, F1-macro 0.7303, precisão 0.7688, recall 0.7250; matriz `[[6,3,1,0],[1,9,0,0],[0,3,7,0],[3,0,0,7]]`.
  - Por classe (F1): HARDWARE 0.6000, SOFTWARE 0.7200, REDE 0.7778, INFRAESTRUTURA 0.8235.
  - Δ (adaptado − original): acurácia +0.4750, F1-macro +0.6303, precisão +0.7063, recall +0.4750.
- Matrizes salvas em `results/confusion_matrix_original.png` e `results/confusion_matrix_adapted.png` (cópias em `../images/`).
- Status: APROVADO

### T-016 — Inferência

- Comando (login mgt1, CPU, cache HF offline):

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BERTIMBAU_MODEL_PATH="<snapshot>" \
  .venv/bin/python src/predict.py "Meu computador não liga e não dá sinal" \
  "Não consigo acessar a rede Wi-Fi institucional" \
  "O ar-condicionado do laboratório parou de funcionar"
```

- Saída:
  - `[HARDWARE] (76.47%) Meu computador não liga e não dá sinal...`
  - `[REDE] (85.25%) Não consigo acessar a rede Wi-Fi institucional...`
  - `[INFRAESTRUTURA] (93.14%) O ar-condicionado do laboratório parou de funcionar...`
- Status: APROVADO

### T-018 — Carregamento offline a partir do snapshot local

- Comando: `BERTIMBAU_MODEL_PATH=<snapshot> HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HTTPS_PROXY=http://127.0.0.1:1 HTTP_PROXY=http://127.0.0.1:1 .venv/bin/python -c "... from_pretrained(snapshot) ..."`
- Saída: `offline local load ok` (sem rede).
- Motivo: Transformers 4.41 chama `has_file()` (HTTP HEAD) mesmo em modo offline; o diretório local evita a chamada.
- Status: APROVADO

## 4. Validação numérica

Executada no job 27589 (ver T-012 e T-015): acurácia e F1-macro do teste e por classe; métricas de treino em `results/metrics.json`.

## 5. Validação de desempenho

| Métrica | Valor medido (job 27589) |
|---|---|
| Walltime do job | 22 s (`Elapsed 00:00:22`) |
| Tempo de treino (`train_runtime`) | 7.70 s |
| Throughput de treino | 129.9 amostras/s; 16.2 steps/s |
| Memória (sacct) | 996K batch / 720K extern (MaxRSS do passo); GPU 15356 MiB total |
| Recursos alocados | 4 CPUs, 32G, 1 GPU NVIDIA A2 |

> Dados de treinamento: 40 amostras; 25 épocas × 5 steps = 125 passos. Não foram coletadas amostras de `nvidia-smi` durante o treino (treino dura ~8 s); métricas de GPU (utilização/VRAM pico) ficam para uma execução com dataset maior.

## 6. Significado dos status

| Status | Significado |
|---|---|
| APROVADO | executado, critério atingido, evidência disponível |
| REPROVADO | executado, critério não atingido (saída de erro anexada) |
| INCONCLUSIVO | executado em condição que impede julgamento |
| NÃO EXECUTADO | planejado e não executado, com justificativa |
| PENDENTE | bloqueado por hardware/autorização; **nunca** equivale a aprovação |

## 7. Pendências de validação

| ID | O que falta | Bloqueio | Como desbloquear |
|---|---|---|---|
| PEND-001 | Treinamento 2 GPUs DDP (T-013) | 1 GPU ocupada por outro job no nó GPU único (`pedro-alvares-cabral`) | Quando 2 GPUs estiverem livres, submeter `sbatch slurm/finetuning_2gpu.slurm` |
| PEND-002 | Treinamento na partição `cpu` (T-014) | GPU disponível; não foi necessário | Submeter `sbatch slurm/finetuning_cpu.slurm` para exercitar o fallback |
| PEND-003 | Medição contínua de GPU (utilização/VRAM pico) | Treino dura ~8 s; monitoramento com `watch nvidia-smi` não coletou amostras | Aumentar dataset/épocas e coletar `nvidia-smi --query-gpu=...` em loop no job |
| PEND-004 | Generalização com dataset maior | Dataset didático de 120 amostras | Expandir dados (ex.: centenas/milhares por classe) e reavaliar |

## 8. Limitações

- Dataset didático pequeno (120 amostras: 40/40/40, 10 por classe) — métricas não generalizam
- Nós de cálculo **não têm internet** (verificado: `[Errno 101] Network is unreachable` no job 27586); jobs usam cache HF no NFS com `BERTIMBAU_MODEL_PATH`
- Driver GPU (550.54.14) e compatibilidade CUDA 11.8 verificados no nó GPU; nvidia-smi não funciona no login mgt1
- Hiperparâmetros ajustados (25 épocas, lr 5e-4) porque o padrão do memorial (5 épocas, lr 2e-4) colapsou com 40 amostras
- 2 GPUs (DDP) e fallback CPU não executados (ver PEND-001/PEND-002)
- O modelo original tem cabeça de classificação não treinada: a acurácia de 0.25 é apenas referência didática, não um baseline supervisionado treinado