#!/usr/bin/env python3
"""
Fine-tuning do BERTimbau com LoRA para classificação de solicitações técnicas.

Este script implementa o treinamento de um modelo BERTimbau base adaptado
com LoRA (Low-Rank Adaptation) para classificar solicitações em 4 categorias:
HARDWARE, SOFTWARE, REDE, INFRAESTRUTURA.
"""

import json
import os
import torch
import numpy as np
from pathlib import Path

from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    set_seed,
)

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
)

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# Configurações globais
# MODEL_NAME aceita o id do Hub ou um diretório local do snapshot (sem rede).
MODEL_NAME = os.environ.get("BERTIMBAU_MODEL_PATH") or "neuralmind/bert-base-portuguese-cased"
NUM_LABELS = 4
LABELS = {
    0: "HARDWARE",
    1: "SOFTWARE",
    2: "REDE",
    3: "INFRAESTRUTURA"
}

# Semente para reprodutibilidade
SEED = 42
set_seed(SEED)

# Hiperparâmetros (sobrescrevíveis por ambiente). Defaults ajustados ao dataset
# didático de 40 amostras: o exemplo do memorial (5 épocas, lr 2e-4, batch 8)
# gera apenas 25 passos de otimização e o adaptador colapsa em uma classe.
TRAIN_EPOCHS = int(os.environ.get("TRAIN_EPOCHS", "25"))
TRAIN_LEARNING_RATE = float(os.environ.get("TRAIN_LEARNING_RATE", "5e-4"))
TRAIN_BATCH_SIZE = int(os.environ.get("TRAIN_BATCH_SIZE", "8"))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"


class TicketDataset(Dataset):
    """Dataset para carregar dados no formato JSONL."""

    def __init__(self, filename: str, tokenizer, max_length: int = 128):
        self.tokenizer = tokenizer
        self.max_length = max_length

        with open(filename, "r", encoding="utf-8") as file:
            self.data = [json.loads(line) for line in file]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index: int):
        item = self.data[index]

        encoding = self.tokenizer(
            item["text"],
            truncation=True,
            max_length=self.max_length,
            padding=False,  # Padding será feito pelo DataCollator
            return_tensors="pt"
        )

        # Remove dimensão extra do batch (1, seq_len) -> (seq_len,)
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        encoding["labels"] = torch.tensor(item["label"], dtype=torch.long)

        return encoding


def compute_metrics(pred):
    """Calcula métricas de avaliação."""
    logits = pred.predictions
    predictions = np.argmax(logits, axis=-1)
    labels = pred.label_ids

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    acc = accuracy_score(labels, predictions)

    # Métricas por classe
    per_class = precision_recall_fscore_support(
        labels, predictions, average=None, zero_division=0
    )

    return {
        "accuracy": acc,
        "f1_macro": f1,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_per_class": per_class[2].tolist(),
        "precision_per_class": per_class[0].tolist(),
        "recall_per_class": per_class[1].tolist(),
    }


def main():
    # Usa GPU se disponível; caso contrário executa em CPU (nós cpu ou login)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank = int(os.environ.get("RANK", 0))
    is_main = rank == 0

    if device.type == "cpu":
        threads = int(os.environ.get("OMP_NUM_THREADS", min(os.cpu_count() or 1, 8)))
        torch.set_num_threads(threads)
        if is_main:
            print(f"AVISO: GPU CUDA não disponível; executando em CPU com {threads} thread(s).")
    elif is_main:
        print(f"GPU disponível: {torch.cuda.get_device_name(0)}")
        print(f"Número de GPUs: {torch.cuda.device_count()}")
        print(f"Memória GPU 0: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    if is_main:
        print(f"Rank: {rank}")

    # Carrega tokenizer
    if is_main:
        print(f"\nCarregando tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Carrega modelo pré-treinado para classificação
    if is_main:
        print(f"Carregando modelo: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()},
    )

    # Configuração do LoRA
    if is_main:
        print("\nConfigurando LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        modules_to_save=["classifier"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    if is_main:
        model.print_trainable_parameters()

    # Carrega datasets
    if is_main:
        print("\nCarregando datasets...")
    train_dataset = TicketDataset(str(DATA_DIR / "train.jsonl"), tokenizer)
    validation_dataset = TicketDataset(str(DATA_DIR / "validation.jsonl"), tokenizer)

    if is_main:
        print(f"Tamanho do treino: {len(train_dataset)}")
        print(f"Tamanho da validação: {len(validation_dataset)}")

    # Argumentos de treinamento
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(RESULTS_DIR / "checkpoints"),
        num_train_epochs=TRAIN_EPOCHS,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=TRAIN_BATCH_SIZE,
        learning_rate=TRAIN_LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        report_to="none",
        fp16=False,  # A2 suporta FP16, mas mantemos FP32 para estabilidade
        dataloader_pin_memory=device.type == "cuda",
        remove_unused_columns=False,
        seed=SEED,
        data_seed=SEED,
    )

    # Data collator para padding dinâmico
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Treinamento
    if is_main:
        print("\nIniciando fine-tuning...")
    train_result = trainer.train()

    # Salva modelo adaptado apenas no processo principal (seguro para DDP/torchrun)
    if trainer.is_world_process_zero():
        output_dir = MODELS_DIR / "bertimbau-lora"
        print(f"\nSalvando modelo em: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        # Salva métricas de treino
        metrics = train_result.metrics
        metrics_path = RESULTS_DIR / "metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)

        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

        print("\nFine-tuning concluído com sucesso!")
        print(f"Métricas salvas em: {metrics_path}")


if __name__ == "__main__":
    main()