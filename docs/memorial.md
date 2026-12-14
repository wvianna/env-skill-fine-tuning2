# Estudo de Caso: Fine-Tuning de um Modelo de Inteligência Artificial em um HPC com GPUs NVIDIA A2

## 1. Objetivo do estudo de caso

Este projeto tem como objetivo apresentar, de maneira prática e didática, o processo de fine-tuning (ajuste fino) de um modelo de Inteligência Artificial previamente treinado, utilizando a infraestrutura de um ambiente HPC (High Performance Computing).

O experimento será desenvolvido em Python, utilizando PyTorch, Hugging Face Transformers e PEFT (Parameter-Efficient Fine-Tuning).

A execução será realizada em um nó computacional equipado com duas GPUs NVIDIA A2, utilizando o gerenciador de recursos Slurm.

O ambiente de software deverá ser organizado utilizando o Spack.

### Objetivos específicos

- Compreender a diferença entre treinamento do zero e fine-tuning.
- Conhecer o funcionamento de um modelo pré-treinado.
- Preparar um conjunto de dados para ajuste fino.
- Implementar fine-tuning utilizando LoRA.
- Executar o treinamento em uma GPU NVIDIA A2.
- Avaliar o comportamento do modelo antes e depois do fine-tuning.
- Medir o tempo de execução e o consumo de memória da GPU.
- Comparar, opcionalmente, a execução com uma e duas GPUs.
- Compreender como o Slurm e o Spack participam do fluxo de trabalho em um HPC.

---

## 2. Descrição do problema

Será desenvolvido um classificador de solicitações técnicas em português.

Imagine uma central de atendimento de uma instituição que recebe solicitações relacionadas a problemas computacionais e de infraestrutura.

O sistema deverá identificar automaticamente a categoria de cada solicitação.

O modelo receberá uma descrição textual e deverá classificá-la em uma das quatro categorias:

| Classe | Categoria | Exemplos |
|---|---|---|
| 0 | Hardware | Problemas com computador, memória e periféricos |
| 1 | Software | Problemas com programas e sistemas operacionais |
| 2 | Rede | Problemas de conexão e acesso à Internet |
| 3 | Infraestrutura | Problemas elétricos e de climatização |

### Exemplos de classificação

Entrada:

"Meu computador não está ligando e não apresenta nenhum sinal de funcionamento."

Saída esperada:

`HARDWARE`

Entrada:

"Não consigo acessar o sistema operacional depois da última atualização."

Saída esperada:

`SOFTWARE`

Entrada:

"A conexão com a rede institucional está muito lenta."

Saída esperada:

`REDE`

Entrada:

"O ar-condicionado do laboratório parou de funcionar."

Saída esperada:

`INFRAESTRUTURA`

O objetivo é adaptar um modelo de linguagem já treinado para reconhecer essas categorias.

---

## 3. Modelo pré-treinado

Será utilizado o modelo:

**BERTimbau Base**

Identificador no Hugging Face:

`neuralmind/bert-base-portuguese-cased`

Esse modelo foi pré-treinado com textos em português e possui aproximadamente 110 milhões de parâmetros.

Sua utilização é interessante porque:

- Já possui conhecimento linguístico em português.
- Não precisamos realizar o treinamento inicial do modelo.
- Podemos aproveitar seus parâmetros previamente aprendidos.
- Podemos adaptá-lo para uma tarefa específica com um conjunto de dados relativamente pequeno.

Página do modelo:

https://huggingface.co/neuralmind/bert-base-portuguese-cased

### 3.1. Arquitetura simplificada

O modelo recebe uma sequência de palavras, transforma essas palavras em representações numéricas e utiliza uma arquitetura Transformer para produzir representações contextualizadas.

Uma camada de classificação será utilizada para determinar a categoria da solicitação.

---

## 4. Conceito de fine-tuning

Fine-tuning é o processo de adaptar um modelo previamente treinado para realizar uma tarefa específica.

Diferentemente do treinamento do zero, não precisamos iniciar com parâmetros aleatórios.

O modelo já possui conhecimentos adquiridos durante seu treinamento original.

No nosso experimento, o processo será:

1. Carregar o BERTimbau pré-treinado.
2. Adicionar uma camada de classificação com quatro saídas.
3. Aplicar LoRA para adaptar parte dos parâmetros do modelo.
4. Preparar os dados de treinamento.
5. Executar o ajuste fino.
6. Avaliar os resultados.

### 4.1. Utilização do LoRA

Será utilizado o método LoRA (Low-Rank Adaptation).

Em vez de atualizar todos os parâmetros do modelo original, o LoRA introduz pequenas matrizes treináveis em determinadas camadas.

Isso reduz a quantidade de parâmetros que precisam ser atualizados durante o fine-tuning.

Vantagens:

- Menor consumo de memória da GPU.
- Menor quantidade de parâmetros treináveis.
- Redução do custo computacional.
- Facilidade para armazenar diferentes adaptações do mesmo modelo.

Para este estudo, utilizaremos uma configuração inicial com:

- Rank (r): 8.
- Alpha: 16.
- Dropout: 0,1.
- Camadas-alvo: query e value da atenção.

---

## 5. Arquitetura do experimento

O fluxo de execução será organizado da seguinte maneira:

```mermaid
flowchart TD
    A[Dados de treinamento] --> B[Preparação dos dados]
    B --> C[Tokenização]
    C --> D[Modelo BERTimbau pré-treinado]
    D --> E[Aplicação do LoRA]
    E --> F[Fine-tuning com PyTorch]
    F --> G[Modelo adaptado]
    G --> H[Avaliação]
    H --> I[Comparação dos resultados]
    I --> J[Inferência com novos textos]
```

### Infraestrutura HPC

```mermaid
flowchart TD
    A[VS Code] --> B[Repositório do projeto]
    B --> C[Spack]
    C --> D[Ambiente Python]
    D --> E[PyTorch e Transformers]
    B --> F[Slurm]
    F --> G[Nó GPU]
    G --> H[GPU NVIDIA A2 0]
    G --> I[GPU NVIDIA A2 1]
    H --> J[Fine-tuning]
    I --> J
    J --> K[Modelo adaptado]
    K --> L[Avaliação]
```

A primeira execução utilizará apenas uma GPU. A utilização simultânea das duas GPUs será uma atividade complementar.

---

## 6. Organização do projeto

Criar o seguinte repositório:

```text
hpc-finetuning-bert/
│
├── README.md
│
├── data/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── scripts/
│   ├── check_gpu.sh
│   ├── prepare_environment.sh
│   └── run_training.sh
│
├── slurm/
│   ├── finetuning_a2.slurm
│   └── finetuning_2gpu.slurm
│
├── results/
│   ├── metrics.json
│   └── training_log.txt
│
├── models/
│
├── spack.yaml
│
└── requirements.txt
```

Os diretórios `models/` e `results/` armazenarão os resultados dos experimentos.

Os arquivos de dados serão mantidos separados dos códigos de treinamento.

---

## 7. Preparação do conjunto de dados

O conjunto de dados será pequeno e criado especificamente para o experimento.

O formato escolhido será JSONL (JSON Lines), em que cada linha representa um registro independente.

Exemplo de `train.jsonl`:

```json
{"text":"O computador não liga quando pressiono o botão de energia.","label":0}
{"text":"O monitor apresenta uma tela preta mesmo com o computador ligado.","label":0}
{"text":"O teclado deixou de funcionar depois de conectar ao computador.","label":0}
{"text":"O sistema operacional apresenta erros durante a inicialização.","label":1}
{"text":"O programa fecha sozinho quando tento abrir um arquivo.","label":1}
{"text":"Não consigo instalar a atualização do aplicativo.","label":1}
{"text":"A conexão Wi-Fi está apresentando interrupções constantes.","label":2}
{"text":"Não consigo acessar os servidores pela rede institucional.","label":2}
{"text":"A Internet está muito lenta no laboratório.","label":2}
{"text":"O ar-condicionado da sala de computadores não está funcionando.","label":3}
{"text":"A iluminação do laboratório está apresentando problemas.","label":3}
{"text":"O quadro elétrico está apresentando sinais de falha.","label":3}
```

Esse conteúdo é apenas um exemplo inicial. O conjunto definitivo deverá conter mais registros, com variações linguísticas e exemplos diferentes para cada categoria.

### 7.1. Divisão dos dados

O conjunto de dados deverá ser separado em três partes:

| Conjunto | Proporção | Finalidade |
|---|---:|---|
| Treinamento | 70% | Ajustar os parâmetros do modelo |
| Validação | 15% | Acompanhar o treinamento |
| Teste | 15% | Avaliar o resultado final |

A divisão deverá ser estratificada, preservando a proporção das quatro classes.

Os exemplos de teste não poderão ser utilizados durante o treinamento ou a escolha dos hiperparâmetros.

**Importante:** um conjunto de dados muito pequeno serve para demonstrar o funcionamento do processo, mas não permite concluir que o modelo está pronto para utilização em produção.

---

## 8. Ambiente computacional utilizando Spack

O Spack será utilizado para organizar as dependências de software do experimento.

Antes de criar o ambiente, verificar os pacotes e compiladores disponíveis:

```bash
spack --version

spack compiler list

spack find

spack find cuda

spack find python
```

Verificar também o ambiente de GPU:

```bash
nvidia-smi
```

O objetivo é identificar:

- Versão do driver NVIDIA.
- Versão CUDA compatível.
- Memória disponível em cada GPU.
- Disponibilidade das duas GPUs.
- Versões de Python e dos compiladores.

### 8.1. Arquivo de ambiente Spack

Criar o arquivo `spack.yaml`.

Exemplo inicial:

```yaml
spack:
  specs:
  - python@3.11
  - cuda

  view: true

  concretizer:
    unify: true
```

Esse arquivo deverá ser ajustado conforme os pacotes, versões e configurações efetivamente disponíveis no HPC.

Não é obrigatório instalar CUDA pelo Spack quando o cluster já fornece uma instalação CUDA compatível por módulos ou outro mecanismo institucional.

Uma alternativa é utilizar o runtime CUDA incluído em uma distribuição compatível do PyTorch, mantendo o driver NVIDIA do sistema.

### 8.2. Criar o ambiente

```bash
spack env create hpc-finetuning spack.yaml

spack env activate hpc-finetuning

spack concretize

spack install
```

Verificar os pacotes:

```bash
spack find
```

**Observação:** Spack e pip possuem funções diferentes. O Spack será utilizado para disponibilizar o ambiente computacional e suas dependências de sistema. As bibliotecas Python do experimento poderão ser instaladas em um ambiente virtual associado ao Python disponibilizado pelo Spack.

---

## 9. Dependências Python

Criar o arquivo `requirements.txt`:

```text
torch
transformers
peft
accelerate
scikit-learn
numpy
tqdm
```

Instalar as dependências:

```bash
python -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

pip install -r requirements.txt
```

A versão do PyTorch deverá ser escolhida de acordo com a compatibilidade entre o driver NVIDIA e o runtime CUDA.

Consultar:

https://pytorch.org/get-started/locally/

Verificar se o PyTorch reconhece as GPUs:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

Resultado esperado:

```text
True
2
```

O resultado poderá ser diferente dependendo do nó e das GPUs disponibilizadas pelo Slurm.

---

## 10. Implementação do treinamento

Criar o arquivo `src/train.py`.

O código deverá:

1. Carregar os dados JSONL.
2. Carregar o tokenizer BERTimbau.
3. Carregar o modelo pré-treinado para classificação.
4. Configurar o LoRA.
5. Preparar os dados para treinamento.
6. Executar o fine-tuning.
7. Salvar o adaptador treinado.
8. Registrar as métricas.

Exemplo de implementação:

```python
import json
import torch
import numpy as np

from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model
)

from sklearn.metrics import accuracy_score, f1_score


MODEL_NAME = "neuralmind/bert-base-portuguese-cased"

NUM_LABELS = 4

LABELS = {
    0: "HARDWARE",
    1: "SOFTWARE",
    2: "REDE",
    3: "INFRAESTRUTURA"
}


class TicketDataset(Dataset):

    def __init__(self, filename, tokenizer):

        self.tokenizer = tokenizer

        with open(filename, "r", encoding="utf-8") as file:
            self.data = [
                json.loads(line)
                for line in file
            ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        item = self.data[index]

        encoding = self.tokenizer(
            item["text"],
            truncation=True,
            max_length=128
        )

        encoding["labels"] = item["label"]

        return encoding


def compute_metrics(pred):

    logits = pred.predictions

    predictions = np.argmax(logits, axis=-1)

    labels = pred.label_ids

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(
            labels,
            predictions,
            average="macro"
        )
    }


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA não disponível.")

    print("GPU:", torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        modules_to_save=["classifier"]
    )

    model = get_peft_model(
        model,
        lora_config
    )

    model.print_trainable_parameters()

    train_dataset = TicketDataset(
        "data/train.jsonl",
        tokenizer
    )

    validation_dataset = TicketDataset(
        "data/validation.jsonl",
        tokenizer
    )

    training_args = TrainingArguments(

        output_dir="results/checkpoints",

        num_train_epochs=5,

        per_device_train_batch_size=8,

        per_device_eval_batch_size=8,

        learning_rate=2e-4,

        weight_decay=0.01,

        logging_steps=5,

        eval_strategy="epoch",

        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model="f1",

        greater_is_better=True,

        report_to="none",

        fp16=False
    )

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        data_collator=DataCollatorWithPadding(
            tokenizer=tokenizer
        ),

        compute_metrics=compute_metrics
    )

    trainer.train()

    model.save_pretrained(
        "models/bertimbau-lora"
    )

    tokenizer.save_pretrained(
        "models/bertimbau-lora"
    )

    print("Fine-tuning concluído.")


if __name__ == "__main__":
    main()
```

**Nota técnica:** esse código é uma implementação inicial para fins didáticos. A versão das bibliotecas Transformers e PEFT deverá ser compatível com as APIs utilizadas. O treinamento deve ser validado com o conjunto de dados completo antes de ser considerado concluído.

---

## 11. Submissão do treinamento pelo Slurm

O treinamento deverá ser executado pelo gerenciador de recursos do HPC.

Criar o arquivo `slurm/finetuning_a2.slurm`:

```bash
#!/bin/bash

#SBATCH --job-name=bertimbau-lora
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err

#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4

#SBATCH --gres=gpu:1

#SBATCH --time=00:30:00

echo "=================================="
echo "Fine-tuning BERTimbau com LoRA"
echo "=================================="

date

nvidia-smi

source .venv/bin/activate

python src/train.py

echo "Treinamento finalizado."

date
```

As diretivas de partição, recursos de GPU e tempo deverão ser adaptadas à configuração real do Slurm no cluster.

Submeter:

```bash
sbatch slurm/finetuning_a2.slurm
```

Consultar os jobs:

```bash
squeue -u $USER
```

Consultar o resultado:

```bash
cat results/slurm-JOBID.out
```

---

## 12. Avaliação do modelo

Depois do fine-tuning, o modelo deverá ser avaliado utilizando dados que não participaram do treinamento.

As métricas utilizadas serão:

### Acurácia

Representa a proporção de classificações corretas.

### Precisão

Indica quantas das classificações realizadas como determinada categoria estavam corretas.

### Recall

Indica quantos dos exemplos reais de determinada categoria foram identificados.

### F1-score

Representa uma combinação entre precisão e recall.

Para este experimento, o F1-score macro será especialmente interessante porque considera o desempenho de todas as categorias com o mesmo peso.

A avaliação deverá apresentar:

- Acurácia.
- Precisão por categoria.
- Recall por categoria.
- F1-score por categoria.
- F1-score macro.
- Matriz de confusão.

Também deverá ser realizada uma comparação entre:

1. Modelo original, sem fine-tuning.
2. Modelo adaptado com LoRA.

Isso permitirá observar se o ajuste fino realmente melhorou o desempenho na tarefa proposta.

---

## 13. Experimento complementar: utilização das duas GPUs

Depois de validar o treinamento em uma GPU, será realizado um segundo experimento utilizando as duas NVIDIA A2.

O objetivo será compreender o treinamento distribuído.

A implementação poderá utilizar PyTorch Distributed Data Parallel (DDP), com execução por meio de:

```bash
torchrun --standalone --nproc_per_node=2 src/train_ddp.py
```

O Slurm deverá reservar as duas GPUs:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
```

A configuração definitiva deverá considerar a forma como o cluster disponibiliza as GPUs e os recursos de CPU.

### Comparação dos experimentos

| Experimento | GPUs | Objetivo |
|---|---:|---|
| A | 1 | Treinamento inicial |
| B | 2 | Treinamento distribuído |
| C | 1 | Avaliação de consumo e tempo |
| D | 2 | Avaliação de desempenho distribuído |

Devem ser registrados:

- Tempo total de treinamento.
- Tempo por época.
- Utilização de GPU.
- Memória utilizada.
- Throughput de amostras por segundo.

**Importante:** para um conjunto de dados pequeno, utilizar duas GPUs pode não trazer ganho de desempenho. O objetivo dessa etapa é demonstrar o funcionamento do treinamento distribuído e compreender os custos de comunicação entre GPUs.

---

## 14. Monitoramento das GPUs

Durante o treinamento, utilizar:

```bash
watch -n 1 nvidia-smi
```

Observar:

- Utilização da GPU.
- Memória ocupada.
- Temperatura.
- Processos associados.
- Consumo de energia, quando disponibilizado pelo driver.

Essas informações deverão ser relacionadas ao tempo de execução do treinamento.

---

## 15. Questões para os alunos

Ao finalizar o experimento, os alunos deverão responder:

1. Qual a diferença entre treinamento do zero e fine-tuning?
2. Por que utilizar um modelo pré-treinado?
3. Qual a função do tokenizer?
4. O que é LoRA?
5. Por que LoRA reduz o número de parâmetros treináveis?
6. Qual a diferença entre treinamento e validação?
7. Por que os dados de teste não podem participar do treinamento?
8. O modelo apresentou melhoria depois do fine-tuning?
9. Qual foi a utilização de memória da GPU?
10. O treinamento com duas GPUs foi mais rápido?
11. Qual a função do Spack no ambiente HPC?
12. Qual a função do Slurm na execução do experimento?

---

## 16. Resultados esperados

Ao finalizar o estudo de caso, deverá existir:

- Ambiente computacional organizado com Spack.
- Ambiente Python funcional.
- Reconhecimento das GPUs NVIDIA A2 pelo PyTorch.
- Conjunto de dados de treinamento, validação e teste.
- Modelo BERTimbau adaptado com LoRA.
- Registro das métricas de avaliação.
- Comparação entre o modelo original e o modelo adaptado.
- Relatório de desempenho computacional.
- Registro da execução pelo Slurm.

---

## 17. Fluxo completo de execução

```mermaid
flowchart TD
    A[Início] --> B[Verificar HPC e GPUs]
    B --> C[Preparar ambiente Spack]
    C --> D[Instalar dependências Python]
    D --> E[Validar PyTorch e CUDA]
    E --> F[Preparar conjunto de dados]
    F --> G[Carregar BERTimbau]
    G --> H[Configurar LoRA]
    H --> I[Submeter job Slurm]
    I --> J[Executar fine-tuning]
    J --> K[Salvar adaptador]
    K --> L[Avaliar modelo]
    L --> M[Comparar resultados]
    M --> N[Relatório final]
    N --> O[Fim]
```

---

## 18. Referências técnicas

### Modelo pré-treinado

- BERTimbau: https://huggingface.co/neuralmind/bert-base-portuguese-cased

### Frameworks

- PyTorch: https://pytorch.org/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- Hugging Face PEFT: https://huggingface.co/docs/peft/
- Scikit-learn: https://scikit-learn.org/

### Fine-tuning e LoRA

- Artigo original LoRA: https://arxiv.org/abs/2106.09685
- Documentação PEFT: https://huggingface.co/docs/peft/

### Infraestrutura HPC

- Spack: https://spack.readthedocs.io/
- Slurm: https://slurm.schedmd.com/documentation.html
- NVIDIA A2: https://www.nvidia.com/en-us/data-center/a2/

---

## 19. Considerações finais

Este estudo de caso apresenta um fluxo de trabalho simplificado para compreender como modelos de Inteligência Artificial podem ser adaptados utilizando uma infraestrutura HPC.

A utilização do BERTimbau permite trabalhar com um modelo previamente treinado em português, enquanto o LoRA possibilita realizar o ajuste fino sem precisar atualizar todos os parâmetros originais.

O Spack organiza o ambiente computacional, o Slurm gerencia a execução dos experimentos e o PyTorch fornece a infraestrutura de treinamento acelerado por GPU.

A primeira etapa deverá ser executada com uma única NVIDIA A2. Posteriormente, o experimento poderá ser ampliado para utilizar as duas GPUs disponíveis no nó.

**O principal resultado pedagógico não será apenas obter um modelo classificador funcional, mas compreender todo o ciclo de vida de um experimento de fine-tuning em um ambiente HPC: preparação, execução, monitoramento, avaliação e documentação.**