#!/usr/bin/env python3
"""
Avaliação do modelo BERTimbau fine-tuned com LoRA.

Compara o modelo original (sem fine-tuning) com o modelo adaptado.
Gera métricas detalhadas e matriz de confusão.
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
)

from peft import PeftModel

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

import matplotlib.pyplot as plt
import seaborn as sns


# Configurações
MODEL_NAME = os.environ.get("BERTIMBAU_MODEL_PATH") or "neuralmind/bert-base-portuguese-cased"
NUM_LABELS = 4
LABELS = {
    0: "HARDWARE",
    1: "SOFTWARE",
    2: "REDE",
    3: "INFRAESTRUTURA"
}
LABEL_NAMES = ["HARDWARE", "SOFTWARE", "REDE", "INFRAESTRUTURA"]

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
            padding=False,
            return_tensors="pt"
        )

        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        encoding["labels"] = torch.tensor(item["label"], dtype=torch.long)

        return encoding


def evaluate_model(model, tokenizer, dataset, device, batch_size=8):
    """Avalia um modelo em um dataset."""
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    eval_args = TrainingArguments(
        output_dir=str(RESULTS_DIR / "eval_tmp"),
        per_device_eval_batch_size=batch_size,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=eval_args,
        data_collator=data_collator,
    )

    predictions = trainer.predict(dataset)
    logits = predictions.predictions
    preds = np.argmax(logits, axis=-1)
    labels = predictions.label_ids

    return preds, labels, logits


def compute_detailed_metrics(labels, preds, label_names):
    """Calcula métricas detalhadas por classe e globais."""
    # Métricas globais
    acc = accuracy_score(labels, preds)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )

    # Métricas por classe
    per_class = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )

    # Matriz de confusão
    cm = confusion_matrix(labels, preds)

    # Relatório de classificação
    report = classification_report(
        labels, preds, target_names=label_names, output_dict=True, zero_division=0
    )

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_weighted": f1_weighted,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "per_class": {
            "precision": per_class[0].tolist(),
            "recall": per_class[1].tolist(),
            "f1": per_class[2].tolist(),
            "support": per_class[3].tolist(),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def plot_confusion_matrix(cm, label_names, title, output_path):
    """Plota e salva matriz de confusão."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
    )
    plt.title(title)
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def print_metrics(metrics, model_name):
    """Imprime métricas formatadas."""
    print(f"\n{'='*60}")
    print(f"RESULTADOS: {model_name}")
    print(f"{'='*60}")
    print(f"Acurácia:           {metrics['accuracy']:.4f}")
    print(f"F1-score (macro):   {metrics['f1_macro']:.4f}")
    print(f"Precision (macro):  {metrics['precision_macro']:.4f}")
    print(f"Recall (macro):     {metrics['recall_macro']:.4f}")
    print(f"F1-score (weighted):{metrics['f1_weighted']:.4f}")
    print(f"\n--- Por Classe ---")
    for i, name in enumerate(LABEL_NAMES):
        print(f"{name:15s} | P: {metrics['per_class']['precision'][i]:.4f} | "
              f"R: {metrics['per_class']['recall'][i]:.4f} | "
              f"F1: {metrics['per_class']['f1'][i]:.4f} | "
              f"Sup: {metrics['per_class']['support'][i]}")
    print(f"\nMatriz de Confusão:")
    cm = np.array(metrics['confusion_matrix'])
    print(cm)


def main():
    # Usa GPU se disponível; caso contrário executa em CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("AVISO: GPU CUDA não disponível; avaliação em CPU.")

    adapter_path = MODELS_DIR / "bertimbau-lora"
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adaptador LoRA não encontrado em {adapter_path}. "
            "Execute o treinamento antes (src/train.py ou job Slurm)."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Carrega tokenizer
    print(f"\nCarregando tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Carrega dataset de teste
    print("Carregando dataset de teste...")
    test_dataset = TicketDataset(str(DATA_DIR / "test.jsonl"), tokenizer)
    print(f"Tamanho do teste: {len(test_dataset)}")

    # ============================================================
    # 1. Modelo ORIGINAL (sem fine-tuning)
    # ============================================================
    print("\n" + "="*60)
    print("AVALIANDO MODELO ORIGINAL (sem fine-tuning)")
    print("="*60)

    model_original = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()},
    ).to(device)

    preds_orig, labels_orig, _ = evaluate_model(model_original, tokenizer, test_dataset, device)
    metrics_orig = compute_detailed_metrics(labels_orig, preds_orig, LABEL_NAMES)
    print_metrics(metrics_orig, "MODELO ORIGINAL (BERTimbau base)")

    # Salva matriz de confusão do modelo original
    plot_confusion_matrix(
        metrics_orig['confusion_matrix'],
        LABEL_NAMES,
        "Matriz de Confusão - Modelo Original",
        str(RESULTS_DIR / "confusion_matrix_original.png")
    )

    # ============================================================
    # 2. Modelo ADAPTADO (com LoRA)
    # ============================================================
    print("\n" + "="*60)
    print("AVALIANDO MODELO ADAPTADO (com LoRA)")
    print("="*60)

    model_base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()},
    )

    # Carrega adaptador LoRA
    model_adapted = PeftModel.from_pretrained(
        model_base, str(adapter_path)
    ).to(device)

    preds_adapt, labels_adapt, _ = evaluate_model(model_adapted, tokenizer, test_dataset, device)
    metrics_adapt = compute_detailed_metrics(labels_adapt, preds_adapt, LABEL_NAMES)
    print_metrics(metrics_adapt, "MODELO ADAPTADO (BERTimbau + LoRA)")

    # Salva matriz de confusão do modelo adaptado
    plot_confusion_matrix(
        metrics_adapt['confusion_matrix'],
        LABEL_NAMES,
        "Matriz de Confusão - Modelo Adaptado (LoRA)",
        str(RESULTS_DIR / "confusion_matrix_adapted.png")
    )

    # ============================================================
    # 3. COMPARAÇÃO
    # ============================================================
    print("\n" + "="*60)
    print("COMPARAÇÃO: ORIGINAL vs ADAPTADO")
    print("="*60)

    comparison = {
        "original": metrics_orig,
        "adapted": metrics_adapt,
        "improvement": {
            "accuracy": metrics_adapt['accuracy'] - metrics_orig['accuracy'],
            "f1_macro": metrics_adapt['f1_macro'] - metrics_orig['f1_macro'],
            "precision_macro": metrics_adapt['precision_macro'] - metrics_orig['precision_macro'],
            "recall_macro": metrics_adapt['recall_macro'] - metrics_orig['recall_macro'],
        }
    }

    print(f"\nΔ Acurácia:           {comparison['improvement']['accuracy']:+.4f}")
    print(f"Δ F1-score (macro):   {comparison['improvement']['f1_macro']:+.4f}")
    print(f"Δ Precision (macro):  {comparison['improvement']['precision_macro']:+.4f}")
    print(f"Δ Recall (macro):     {comparison['improvement']['recall_macro']:+.4f}")

    print(f"\n--- Melhoria por Classe (F1) ---")
    for i, name in enumerate(LABEL_NAMES):
        delta = metrics_adapt['per_class']['f1'][i] - metrics_orig['per_class']['f1'][i]
        print(f"{name:15s} | ΔF1: {delta:+.4f}")

    # Salva resultados completos
    with open(RESULTS_DIR / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    print(f"\nResultados salvos em: {RESULTS_DIR / 'evaluation_results.json'}")
    print(f"Matrizes de confusão salvas em: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()