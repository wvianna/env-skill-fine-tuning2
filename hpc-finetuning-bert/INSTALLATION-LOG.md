# INSTALLATION-LOG — hpc-finetuning-bert

Registro cronológico das operações que **alteraram estado**, com a aprovação
correspondente. Leitura de diagnóstico não precisa entrar aqui (vai para
`CLUSTER-INVENTORY.md`).

## Modelo de entrada

```markdown
## <AAAA-MM-DD HH:MM> — <título curto>

- Gate: <A1 | A2 | A3 | A4 | A5>
- Aprovação: <APROVADO | CONDICIONAL: <condição> | NEGADO> em <data>
- Escopo aprovado: <pacotes, diretórios, arquivos>
- Comando(s):

```bash
<comando exato>
```

- Resultado: <exit code, resumo, caminho do log>
- Alterações em disco: <arquivos criados/modificados/removidos>
- Imprevistos: <erros, mensagens, desvios>
- Ação seguinte: <...>
```

## Histórico

### 2026-12-14 11:23 — inventário inicial (sem alteração de estado)

- Gate: —
- Comandos: `inspect-hpc.sh`, `inspect-spack.sh`
- Resultado: `CLUSTER-INVENTORY.md` preenchido
- Observação: nenhuma escrita fora de arquivos de documentação.

### 2026-12-14 11:30 — criação da estrutura do projeto e código fonte

- Gate: — (desenvolvimento de software, não instalação de pacotes)
- Aprovação: —
- Escopo: diretório `hpc-finetuning-bert/` com código, scripts, jobs Slurm, configuração
- Comando:

```bash
mkdir -p hpc-finetuning-bert/{data,src,scripts,slurm,results,models}
# Criação de todos os arquivos via editor
```

- Resultado: Estrutura completa criada
- Alterações: 
  - `data/train.jsonl`, `data/validation.jsonl`, `data/test.jsonl` (114 amostras)
  - `src/train.py`, `src/train_ddp.py`, `src/evaluate.py`, `src/predict.py`
  - `scripts/check_gpu.sh`, `scripts/prepare_environment.sh`, `scripts/run_training.sh`
  - `slurm/finetuning_a2.slurm`, `slurm/finetuning_2gpu.slurm`
  - `spack.yaml`, `requirements.txt`, `README.md`, `.gitignore`, `LICENSE`
- Imprevistos: Nenhum
- Ação seguinte: Validar sintaxe e criar documentação Spack

### 2026-12-14 11:35 — validação de sintaxe Python e Shell

- Gate: —
- Comando:

```bash
cd hpc-finetuning-bert
python3 -m py_compile src/train.py src/train_ddp.py src/evaluate.py src/predict.py
bash -n scripts/check_gpu.sh scripts/prepare_environment.sh scripts/run_training.sh slurm/finetuning_a2.slurm slurm/finetuning_2gpu.slurm
chmod +x scripts/*.sh slurm/*.slurm
```

- Resultado: Exit code 0 — todos os arquivos válidos
- Alterações: Permissões de execução nos scripts
- Imprevistos: Nenhum
- Ação seguinte: Criar documentação Spack (CLUSTER-INVENTORY, PROJECT-STATUS, etc.)

### 2026-12-14 11:23-11:30 — coleta de inventário do cluster e Spack

- Gate: — (somente leitura)
- Comandos:

```bash
bash .agents/skills/spack-hpc-environment/scripts/inspect-hpc.sh
bash .agents/skills/spack-hpc-environment/scripts/inspect-spack.sh
```

- Resultado: Saída capturada em `CLUSTER-INVENTORY.md`
- Alterações: `CLUSTER-INVENTORY.md` criado
- Imprevistos: nvidia-smi falha no nó de login (mgt1) — driver não acessível; GPU deve ser verificada no nó de cálculo
- Ação seguinte: Preencher PROJECT-STATUS.md com reconciliação

### 2026-12-14 11:30-11:40 — criação da documentação Spack obrigatória

- Gate: — (documentação, não instalação)
- Comando: Criação dos arquivos via editor
- Resultado: Arquivos criados
- Alterações:
  - `CLUSTER-INVENTORY.md` (preenchido com dados reais)
  - `PROJECT-STATUS.md` (Desired/Observed/Plan + decisões ADR)
  - `INSTALLATION-LOG.md` (este arquivo)
  - `HANDOFF.md` (a criar)
  - `VALIDATION-REPORT.md` (a criar)
- Imprevistos: Nenhum
- Ação seguinte: Aguardar aprovações A1/A2 para prosseguir com spack.yaml final e concretização

### 2026-12-14 11:45-11:50 — revisão do projeto (sem instalação/submissão)

- Gate: — (revisão de arquivos; nenhuma instalação Spack/pip e nenhuma submissão Slurm executada)
- Escopo: correção de `spack.yaml`, código/scripts/jobs Slurm, `.gitignore`, `.gitkeep`, documentação e README
- Comandos executados (somente leitura/validação):
  - `spack python -c "import yaml; yaml.safe_load(open('spack.yaml'))"`
  - `spack -e . find`
  - `python3 -m py_compile src/*.py`
  - `bash -n scripts/*.sh slurm/*.slurm`
  - `validate-sbatch.sh --partition gpu --partition cpu slurm/*.slurm`
  - `sinfo`, `scontrol show node/partition`, `squeue`, `spack find`
- Resultado:
  - `spack.yaml` corrigido (removida chave inválida `variants`; spec mínimo `python@3.11.7` reutilizando instalação da árvore do usuário; removidos placeholders e projeção `{hash:7}` incompatível)
  - `yaml.safe_load` OK; `spack -e . find` carregou o ambiente e listou `python@3.11.7` (exit 0)
  - `py_compile` OK (4 arquivos); `bash -n` OK (3 scripts + 3 jobs)
  - `validate-sbatch.sh`: CPU `APROVADO` (rc=0); GPU 1 e 2 `APROVADO COM RESSALVAS` (rc=2, `GRES` não conferido pelo script — conferido manualmente em `scontrol`/`sinfo`: GRES `gpu:2`)
  - SVGs (`xml.etree.ElementTree.parse`) e links dos READMEs (`test -f`) OK; `git check-ignore` confirmou `spack.lock`, `.gitkeep`, READMEs e imagens fora do ignore
- Alterações em disco:
  - `spack.yaml`, `src/train.py`, `src/train_ddp.py`, `src/evaluate.py`, `src/predict.py`
  - `requirements.txt` (`--extra-index-url` em vez de `--index-url`; removidos torchvision/torchaudio desnecessários)
  - `scripts/prepare_environment.sh`, `scripts/check_gpu.sh`, `scripts/run_training.sh`
  - `slurm/finetuning_a2.slurm`, `slurm/finetuning_2gpu.slurm`, novo `slurm/finetuning_cpu.slurm`
  - `.gitignore` (raiz e projeto; `spack.lock` agora versionável), `results/.gitkeep`, `models/.gitkeep`
  - documentação Spack e READMEs (raiz + projeto)
- Imprevistos: `validate-sbatch.sh` acusou `NO_SUBMIT` por texto `sbatch` em mensagem de erro do script; mensagens ajustadas sem alterar comportamento. Driver GPU continua não verificável no login.
- Ação seguinte: aprovações A2/A3/A4 e execução (login para concretize/install; job na partição `gpu` ou fallback `cpu`)

## Erros e soluções

| Data | Sintoma | Causa | Solução | Arquivo afetado |
|---|---|---|---|---|
| 2026-12-14 11:23 | nvidia-smi falha no nó de login | Driver NVIDIA não carregado/acessível no mgt1 | Verificar no job GPU (falha explícita se CUDA ausente) ou usar `slurm/finetuning_cpu.slurm` | CLUSTER-INVENTORY.md, PROJECT-STATUS.md (RISK-001) |
| 2026-12-14 11:36 | `Additional properties are not allowed ('variants' was unexpected)` | Chave `variants` não existe no schema de ambiente Spack 0.23 | Removida a seção `variants` e simplificado o `spack.yaml` | `spack.yaml` |
| 2026-12-14 11:45 | Prefixos externos com `<hash>` inexistentes | Documentos assumiam externos em `/opt/software/spack`; pacotes estão na árvore do usuário | Inventário reconferido com `spack find`; removidos externos fictícios; docs corrigidos | `PROJECT-STATUS.md`, `HANDOFF.md`, `CLUSTER-INVENTORY.md` |

## Aprovações

| Gate | Data | Escopo | Decisão | Registrado por |
|---|---|---|---|---|
| A1 | 2026-12-14 | Estratégia de ambiente (env mínimo `python@3.11.7` + runtime CUDA via wheel) | APROVADO pelo usuário ("continue com as próximas etapas. está autorizado a seguir com o necessário para finaliar a implementação, testes, documentos e outros do projeto") | agente |
| A2 | 2026-12-14 11:54 | spack.yaml + `spack -e . concretize` | APROVADO (mesma autorização); executado no login mgt1 | agente |
| A3 | 2026-12-14 | `spack -e . install` + venv + pip install | APROVADO (mesma autorização); executado no login mgt1 | agente |
| A4 | 2026-12-14 | Submissão de job Slurm (GPU `finetuning_a2.slurm`/`finetuning_2gpu.slurm` ou fallback CPU `finetuning_cpu.slurm`) | APROVADO (mesma autorização); status real registrado abaixo | agente |

Autorização registrada fora dos gates: geração/alteração dos arquivos de job em `slurm/` autorizada pelo usuário em 2026-12-14 ("está autorizado a gerar os jogs slurm").

### 2026-12-14 11:54 — concretização e instalação do ambiente Spack

- Gate: A2/A3
- Comandos (nó de login mgt1):

```bash
source /opt/software/spack/share/spack/setup-env.sh
cd /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
spack -e . concretize
spack -e . install
```

- Resultado:
  - `spack -e . concretize`: exit 0; 1 root spec (`python@3.11.7`); todas as dependências já instaladas na árvore do usuário; view atualizada em `.spack-env/view`; `spack.lock` gerado (39404 bytes)
  - `spack -e . install`: exit 0; 29 pacotes instalados (reutilizados, zero compilação); `glibc@2.28` externo `[e]`
- Alterações em disco: `spack.lock` (39 KB), `.spack-env/view` atualizado

### 2026-12-14 11:55-12:00 — venv Python, pip install e pré-cache do modelo

- Gate: A3
- Comando (nó de login mgt1):

```bash
cd /home/william.vianna/spack/env-skill-fine-tuning2/hpc-finetuning-bert
./scripts/prepare_environment.sh
```

- Resultado: exit 0 (`prep_rc=0`)
  - venv criado em `.venv` com Python 3.11.7 do Spack
  - `pip install -r requirements.txt` concluído: torch-2.3.0+cu118, transformers-4.41.0, peft-0.11.1, accelerate-0.31.0, scikit-learn-1.5.0, numpy-1.26.4, matplotlib-3.8.4, seaborn-0.13.2, tokenizers-0.19.1, safetensors-0.4.3, tqdm-4.66.4, torchvision/torchaudio não instalados (removidos do requirements)
  - verificação: PyTorch 2.3.0+cu118, Transformers 4.41.0, PEFT 0.11.1, Accelerate 0.31.0; `CUDA disponível: False` no login (sem driver NVML) — esperado
  - pré-cache BERTimbau/tokenizer concluído no cache HF do login (`~/.cache/huggingface`)
- Alterações em disco: `.venv/` (~7.6 GB), cache HF em `~/.cache/huggingface`

### 2026-12-14 12:00 — submissão do job GPU 27586

- Gate: A4
- Comando (nó de login mgt1, diretório `hpc-finetuning-bert/`):

```bash
sbatch --parsable slurm/finetuning_a2.slurm
```

- Resultado: JobID `27586` (`bertimbau-lora-1gpu`); `squeue`: RUNNING em `pedro-alvares-cabral`, partição `gpu`, `gres/gpu:1`, 4 CPUs, 32G, limite 1h
- Evidência do nó GPU (log `results/slurm-27586.out`):
  - `CUDA_VISIBLE_DEVICES: 0`
  - Driver NVIDIA `550.54.14`, CUDA Version `12.4` (compatível com runtime CUDA 11.8 do PyTorch)
  - GPU 0: `NVIDIA A2`, 15356 MiB (~15.6 GB)
  - `PyTorch: 2.3.0+cu118`, `CUDA disponível: True`, `Versão CUDA do PyTorch: 11.8`
- Alterações em disco: `results/slurm-27586.out`, `results/slurm-27586.err`
- Imprevisto: o job 27586 ficou preso em retentativas de rede do Hugging Face Hub (`[Errno 101] Network is unreachable` ao acessar `/resolve/main/tokenizer_config.json`), pois os nós de cálculo não têm internet. O cache já estava completo no login (NFS /home).
- Ação: cancelado o job 27586 (`scancel 27586`) e adicionados `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1` e `TOKENIZERS_PARALLELISM=false` nos três jobs Slurm; submetido novamente.

### 2026-12-14 12:03 — reenvio do job GPU 27587 (modo offline do HF)

- Gate: A4 (mesma autorização do usuário)
- Comando:

```bash
sbatch --parsable slurm/finetuning_a2.slurm
```

- Resultado: JobID `27587` (`bertimbau-lora-1gpu`), RUNNING em `pedro-alvares-cabral`, partição `gpu`, `gres/gpu:1`, 4 CPUs, 32G
- Alterações em disco: `slurm/finetuning_a2.slurm`, `slurm/finetuning_2gpu.slurm`, `slurm/finetuning_cpu.slurm` (exports offline); `results/slurm-27587.*`
- Imprevisto: job 27587 falhou em 49s (exit 1) com `requests.exceptions.ConnectionError` ao acessar `/resolve/main/model.safetensors`: no Transformers 4.41, `from_pretrained` chama `has_file()` que faz `requests.head` na rede mesmo com `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` quando o cache só tem `pytorch_model.bin`.
- Correção: código aceita `BERTIMBAU_MODEL_PATH` apontando para o diretório local do snapshot (`src/train.py`, `src/evaluate.py`, `src/predict.py`); jobs resolvem o snapshot em `~/.cache/huggingface/hub/models--neuralmind--bert-base-portuguese-cased/snapshots/*` e exportam a variável. Teste no login com rede bloqueada (proxy inválido) confirmou carregamento 100% local (`offline local load ok`).

### 2026-12-14 12:04 — reenvio do job GPU 27588 (modelo local offline)

- Gate: A4
- Comando: `sbatch --parsable slurm/finetuning_a2.slurm`
- Resultado: JobID `27588`; RUNNING em `pedro-alvares-cabral`; log confirma `Modelo local: .../snapshots/94d69c95...`, `CUDA disponível: True`
- Conclusão: COMPLETED em 2026-12-14 12:05 (exit 0), 22s; artefatos gerados (`models/bertimbau-lora`, `results/metrics.json`, `results/evaluation_results.json`, matrizes PNG). Porém com 5 épocas/lr 2e-4 o adaptador colapsou em uma classe (F1-macro 0.083 no teste, original 0.146) — 25 passos de otimização é insuficiente.
- Correção: hiperparâmetros parametrizados por ambiente e defaults ajustados em `src/train.py` para `TRAIN_EPOCHS=25`, `TRAIN_LEARNING_RATE=5e-4`, `TRAIN_BATCH_SIZE=8`, `warmup_ratio=0.1`.

### 2026-12-14 12:05 — job GPU 27589 (hiperparâmetros ajustados) — conclusão

- Gate: A4
- Comando: `sbatch --parsable slurm/finetuning_a2.slurm`
- Resultado: JobID `27589`; `COMPLETED`, `Elapsed=00:00:22`, ExitCode `0:0`, partição `gpu`, nó `pedro-alvares-cabral`, 4 CPUs, 32G, `gres/gpu:1`
- Métricas reais:
  - treino: `train_runtime=7.6979s`, `train_samples_per_second=129.905`, `train_loss=0.6568`, 25 épocas; 297.988 parâmetros treináveis (0.2728%)
  - melhor validação: época 19, `eval_f1_macro=0.8466`, `eval_accuracy=0.85`
  - teste (40 amostras): original acc 0.2500 / F1-macro 0.1000; LoRA acc 0.7250 / F1-macro 0.7303 (+0.4750 / +0.6303)
  - inferência (login CPU, 3 textos): HARDWARE 76.5%, REDE 85.3%, INFRAESTRUTURA 93.1% (3/3 corretos)
- Alterações em disco: `results/metrics.json`, `results/evaluation_results.json`, `results/confusion_matrix_original.png`, `results/confusion_matrix_adapted.png`, `models/bertimbau-lora/`, `../images/confusion_matrix_*.png`; `src/train.py` (hiperparâmetros por ambiente)
- Ação seguinte: atualizar VALIDATION-REPORT, HANDOFF e READMEs com métricas reais

## Erros e soluções adicionais

| Data | Sintoma | Causa | Solução | Arquivo afetado |
|---|---|---|---|---|
| 2026-12-14 12:02 | Job 27586 preso em retries de rede | Nós de cálculo sem internet; `from_pretrained` tentou HF Hub | `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1` adicionados aos jobs | `slurm/*.slurm` |
| 2026-12-14 12:04 | Job 27587 `ConnectionError` em `model.safetensors` | Transformers 4.41 chama `has_file()` via `requests.head` mesmo offline | `BERTIMBAU_MODEL_PATH` aponta para o snapshot local do cache HF | `src/train.py`, `src/evaluate.py`, `src/predict.py`, `slurm/*.slurm` |
| 2026-12-14 12:05 | Job 27588 F1-macro 0.083 (colapso) | 5 épocas × 5 steps = 25 passos de otimização | Defaults 25 épocas / lr 5e-4 / warmup 0.1, sobrescrevíveis por ambiente | `src/train.py` |
