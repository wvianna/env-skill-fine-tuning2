# CLUSTER-INVENTORY — Cluster HPC (mgt1 / pedro-alvares-cabral)

> Coletado em: 2026-12-14 11:23 · Nó: mgt1 · Executor: william.vianna
> Revisado em: 2026-12-14 11:49 (prefixos reais, pacotes da árvore do usuário, estado Slurm)
> Comandos: `inspect-hpc.sh`, `inspect-spack.sh`, `spack find`, `sinfo`, `scontrol` (somente leitura)
> Estado dinâmico: **reconfirme** antes de reutilizar (fila, versões, externos mudam).

## 1. Sistema

| Item | Valor | Confiança |
|---|---|---|
| Distribuição | Rocky Linux 8.9 (Green Obsidian) | CONFIRMADO |
| Kernel | 4.18.0-513.5.1.el8_9.x86_64 | CONFIRMADO |
| Arquitetura | x86_64 | CONFIRMADO |
| Hostname do nó de login | mgt1 | CONFIRMADO |
| NFS/Lustre montado | /home (mgt1-ice1-1:/export/home), /opt/software (mgt1-ice1-1:/export/software) | CONFIRMADO |

## 2. CPU e memória

| Item | Valor |
|---|---|
| Modelo | AMD EPYC 7302 16-Core Processor |
| Sockets / núcleos / threads | 2 sockets / 16 cores por socket / 2 threads por core = 64 CPUs lógicas |
| ISA relevante | AVX2, FMA, SSE4.2, AES-NI, SHA-NI (sem AVX-512) |
| NUMA | 2 nós NUMA (node0: CPUs 0-15,32-47; node1: CPUs 16-31,48-63) |
| Memória por nó | 251 GiB total (194 GiB disponível) |

Implicação: não usar `-march=native` entre nós heterogêneos; não há AVX-512; usar `-march=znver2` ou `-march=znver3` para EPYC 7302 (Zen 2).

## 3. GPU e aceleradores

| Item | Valor |
|---|---|
| Modelo | NVIDIA A2 (2 GPUs no nó pedro-alvares-cabral) |
| Quantidade por nó | 2 (partição gpu) |
| Memória | 16 GB por GPU (A2) |
| Compute capability | 8.0 (Ampere) |
| Driver | Verificado no nó GPU em 2026-12-14 12:00 (job 27586): NVIDIA `550.54.14`, CUDA Version `12.4`; GPU 0 NVIDIA A2 com 15356 MiB (~15.6 GB); PyTorch 2.3.0+cu118 com `CUDA disponível: True` (runtime CUDA 11.8). Não visível no login mgt1. |
| Estado no Slurm (2026-12-14 11:49) | Partição `gpu` UP; nó `pedro-alvares-cabral` MIXED; GRES `gpu:2`; AllocTRES `gres/gpu=1` (1 GPU alocada, 1 livre no instante da consulta) |
| Toolkit disponível | CUDA 11.8.0 na árvore do usuário e 12.3.2/12.4.1/12.9 em árvores Spack; PyTorch 2.3.0+cu118 traz runtime CUDA no wheel (toolkit não é exigido no job) |

## 4. Scheduler

| Item | Valor |
|---|---|
| Scheduler / versão | Slurm 23.11.8 (campo Version de `scontrol show node`) |
| Partições | `cpu` (default), `gpu` |
| Nós por partição | cpu: 2 nós (bartolomeu-dias, vasco-da-gama); gpu: 1 nó (pedro-alvares-cabral) |
| Estado observado (2026-12-14 11:49) | `cpu` UP: vasco-da-gama MIXED (46/18 CPUs aloc/livres), bartolomeu-dias ALLOC (64/0); `gpu` UP: pedro-alvares-cabral MIXED (16/48 CPUs, 1/2 GPUs alocadas) |
| GRES | gpu:2 (partição gpu) |
| CPUs/memória por nó | 64 CPUs, 257113 MB (~251 GiB) por nó |
| Tempo máximo | UNLIMITED (DefaultTime=1-00:00:00) |
| Política de compartilhamento | OverSubscribe=NO (exclusivo) |

## 5. Spack

| Item | Valor |
|---|---|
| Versão | 0.23.1 |
| Raiz (`spack location -r`) | /opt/software/spack |
| Permissão da raiz | Somente leitura (instalação institucional) |
| `install_tree` efetivo | /home/william.vianna/spack (configuração do usuário) |
| Projeção padrão do install_tree | `{architecture}/{compiler.name}-{compiler.version}/{name}-{version}-{hash}` (hash completo) |
| Repositórios | builtin (/opt/software/spack/var/spack/repos/builtin) |
| Compiladores registrados | gcc@8.5.0 (rocky8-x86_64) |
| Ambientes existentes | Nenhum ambiente nomeado registrado; ambiente por diretório em `hpc-finetuning-bert/` (não concretizado) |
| Build cache configurado | Não |
| Pacotes já instalados na árvore do usuário | Muitos (python@3.11.7, cuda@11.8.0, cudnn 8.8/8.9, cutensor, openblas 0.3.26, openmpi 5.0.3, py-pip, py-setuptools, py-wheel, boost, cmake, etc.) |

## 6. Pacotes e externos relevantes

| Pacote | Versão | Prefixo (árvore do usuário) | Papel | Confiança |
|---|---|---|---|---|
| python | 3.11.7 | `/home/william.vianna/spack/linux-rocky8-zen/gcc-8.5.0/python-3.11.7-d2ytb5rtbatrzqxpdhknikmfepzoaa6f` | Base do venv (spec do `spack.yaml`) | CONFIRMADO (`spack find`) |
| cuda | 11.8.0 | `/home/william.vianna/spack/linux-rocky8-zen/gcc-8.5.0/cuda-11.8.0-umytisc7hrce4ystsvplkbkd3olbudoi` | Toolkit GPU (não declarado como spec) | CONFIRMADO |
| cudnn | 8.9.7.29-11 | `/home/william.vianna/spack/linux-rocky8-zen/gcc-8.5.0/cudnn-8.9.7.29-11-6s5cbb2ky2u6kotumun7abh654j3re6q` | cuDNN (não declarado) | CONFIRMADO |
| cudnn | 8.8.1.3-11 | `/home/william.vianna/spack/linux-rocky8-zen/gcc-8.5.0/cudnn-8.8.1.3-11-y6wr6ds66n3i5as4usykjmgsmnhnu4si` | cuDNN (não declarado) | CONFIRMADO |
| cutensor | 2.0.1.2 | `/home/william.vianna/spack/linux-rocky8-zen/gcc-8.5.0/cutensor-2.0.1.2-nx4s3tof7wkknhdayzpdflpuiajnmft6` | cuTENSOR (não necessário) | CONFIRMADO |
| openblas | 0.3.26 | `.../openblas-0.3.26-z4d3g2qpucaggheiung2qkks45hsk5yx` e `...-hfd4q5spdho4hz2e4qtfuq62fmqsw5a6` | BLAS (não declarado; wheel do PyTorch traz BLAS) | CONFIRMADO |
| openmpi | 5.0.3 | `/home/william.vianna/spack/linux-rocky8-zen/gcc-8.5.0/openmpi-5.0.3-yphehqokidtgtddcj2qox5soorpymqec` | MPI (não usado; DDP usa NCCL) | CONFIRMADO |
| py-pip | 23.0 / 23.1.2 | `.../py-pip-23.0-...`, `.../py-pip-23.1.2-...` | pip (venv usa ensurepip 23.2.1 do Python 3.11.7) | CONFIRMADO |
| py-setuptools | 57.4.0 / 59.4.0 / 69.2.0 | árvore do usuário | build Python | CONFIRMADO |
| py-wheel | 0.41.2 | árvore do usuário | build Python | CONFIRMADO |
| gcc | 8.5.0 | `/usr` (`/usr/bin/gcc`) | Compilador registrado | CONFIRMADO |

## 7. Armazenamento e rede

| Item | Valor |
|---|---|
| Home | /home (NFS, 77T total, 57T livre) |
| `/tmp` | Local (não reportado separadamente) |
| Cota | Não reportada |
| Internet no login | Sim — Hugging Face Hub acessível (HTTP 307 em 2026-12-14 11:45) |
| Internet nos nós | **Não** — verificado nos jobs 27586/27587 em `pedro-alvares-cabral`: `[Errno 101] Network is unreachable` ao acessar `huggingface.co`; usar cache HF no NFS + `BERTIMBAU_MODEL_PATH` |
| Proxy | Não reportado |

## 8. Políticas e restrições

- Instalação de pacotes: Permitida em `/home/william.vianna/spack` (install_tree do usuário)
- Compilação em nó de cálculo: Não verificada (política típica: permitida via job)
- Submissão: Via `sbatch`/`srun` nas partições `cpu` ou `gpu`
- Aprovação necessária: Não reportada explicitamente
- Proibições explícitas: sudo, driver, scheduler, NFS, configuração institucional do Spack

## 9. Limitações da coleta

- GPU/driver verificado no nó `pedro-alvares-cabral` (job 27589): driver 550.54.14, CUDA 12.4, A2 15356 MiB, PyTorch CUDA True; não visível no login mgt1
- Versão do Slurm verificada: 23.11.8 (campo Version de `scontrol show node`)
- openblas 0.3.26 e openmpi 5.0.3 confirmados na árvore do usuário (`spack find`)
- Internet nos nós de cálculo verificada como indisponível (job 27586/27587)
- Cota de disco não reportada

## 10. Conclusões para o plano

1. **Reutilizar Python 3.11.7 já instalado na árvore do usuário** (`/home/william.vianna/spack`) como base do venv
2. **Não declarar CUDA/cuDNN como specs**: o wheel `torch==2.3.0+cu118` traz o runtime CUDA e usa o driver NVIDIA do nó; o toolkit não é exigido em runtime
3. **Ambiente Spack mínimo (`python@3.11.7`)** com `view: true` e `concretizer.unify: true`; projeção padrão `{hash}` da config global do usuário
4. **Usar partição `gpu` com GRES `gpu:1`/`gpu:2`** quando houver GPU disponível; **fallback na partição `cpu`** (`slurm/finetuning_cpu.slurm`, 16 CPUs) se GPU/driver estiverem indisponíveis
5. **Concretizar apenas no nó de login (mgt1)**; versionar `spack.lock`; não rodar `spack concretize`/`install` em nó de cálculo
6. **Não há AVX-512** — usar flags de compilação compatíveis com Zen 2 (AVX2/FMA)
7. **Nó GPU único (pedro-alvares-cabral)** com 2 A2, atualmente compartilhado — verificar disponibilidade no momento da submissão
8. **Pré-carregar modelo/tokenizer no login** (internet confirmada) para evitar dependência de rede nos nós de cálculo