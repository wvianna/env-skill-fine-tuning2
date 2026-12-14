#!/usr/bin/env python3
"""Gera as figuras e os dados derivados do artigo a partir dos resultados do job 27589.

Fontes (não modificar):
  hpc-finetuning-bert/results/slurm-27589.out
  hpc-finetuning-bert/results/evaluation_results.json
  hpc-finetuning-bert/results/confusion_matrix_original.png
  hpc-finetuning-bert/results/confusion_matrix_adapted.png

Uso (a partir de qualquer diretório):
  /usr/bin/python3 docs/artigo/scripts/make_figures.py
"""
import ast
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "hpc-finetuning-bert" / "results"
FIG = ROOT / "docs" / "artigo" / "figures"
DATA = ROOT / "docs" / "artigo" / "data"


def parse_eval_log(path: Path):
    """Extrai métricas por época do log do Trainer (linhas de dicionário Python)."""
    train_loss = {}
    eval_rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            d = ast.literal_eval(line)
        except (ValueError, SyntaxError):
            continue
        if not isinstance(d, dict) or "epoch" not in d:
            continue
        epoch = int(round(d["epoch"]))
        if "loss" in d and "grad_norm" in d:
            train_loss[epoch] = float(d["loss"])
        if "eval_f1_macro" in d:
            eval_rows.append({
                "epoch": epoch,
                "eval_loss": float(d["eval_loss"]),
                "eval_accuracy": float(d["eval_accuracy"]),
                "eval_f1_macro": float(d["eval_f1_macro"]),
            })
    eval_rows.sort(key=lambda r: r["epoch"])
    return train_loss, eval_rows


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    train_loss, eval_rows = parse_eval_log(RESULTS / "slurm-27589.out")
    if not eval_rows:
        raise RuntimeError("Nenhuma métrica de avaliação encontrada no log do job 27589")

    # CSV reproduzível
    csv_path = DATA / "curvas_treinamento.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "eval_loss", "eval_accuracy", "eval_f1_macro"])
        for r in eval_rows:
            e = r["epoch"]
            tl = f"{train_loss[e]:.6f}" if e in train_loss else ""
            w.writerow([e, tl, f"{r['eval_loss']:.6f}", f"{r['eval_accuracy']:.6f}", f"{r['eval_f1_macro']:.6f}"])

    epochs = [r["epoch"] for r in eval_rows]

    # Figura: curvas de treino/validação
    fig, ax1 = plt.subplots(figsize=(7.2, 4.2))
    ax1.plot(epochs, [r["eval_f1_macro"] for r in eval_rows], marker="o", markersize=3.5,
             color="#1f77b4", label="F1-macro (validação)")
    ax1.plot(epochs, [r["eval_accuracy"] for r in eval_rows], marker="s", markersize=3,
             color="#2ca02c", label="Acurácia (validação)")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Métrica de validação")
    ax1.set_ylim(0, 1.0)
    ax1.set_xlim(1, max(epochs))
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(epochs, [r["eval_loss"] for r in eval_rows], linestyle="--", color="#d62728",
             label="Perda (validação)")
    if train_loss:
        ax2.plot(epochs, [train_loss[e] for e in epochs], linestyle=":", color="#7f7f7f",
                 label="Perda (treino)")
    ax2.set_ylabel("Perda")
    ax2.set_ylim(0, 1.6)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8, framealpha=0.9)
    ax1.set_title("Evolução do treinamento (job 27589, 25 épocas)")
    fig.tight_layout()
    fig.savefig(FIG / "curva_treinamento.pdf")
    fig.savefig(FIG / "curva_treinamento.png", dpi=160)
    plt.close(fig)

    # Figura: F1 e acurácia por classe (original x LoRA)
    ev = json.loads((RESULTS / "evaluation_results.json").read_text(encoding="utf-8"))
    classes = ["HARDWARE", "SOFTWARE", "REDE", "INFRAESTRUTURA"]
    orig_f1 = ev["original"]["per_class"]["f1"]
    adap_f1 = ev["adapted"]["per_class"]["f1"]

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = range(len(classes))
    width = 0.38
    b1 = ax.bar([i - width / 2 for i in x], orig_f1, width, label="Original (cabeça não treinada)", color="#bdbdbd")
    b2 = ax.bar([i + width / 2 for i in x], adap_f1, width, label="BERTimbau + LoRA", color="#1f77b4")
    ax.set_xticks(list(x))
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("F1-score por classe")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("F1-score por classe no conjunto de teste (40 amostras)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "f1_por_classe.pdf")
    fig.savefig(FIG / "f1_por_classe.png", dpi=160)
    plt.close(fig)

    # Matrizes de confusão já geradas por src/evaluate.py
    for name in ("confusion_matrix_original.png", "confusion_matrix_adapted.png"):
        shutil.copyfile(RESULTS / name, FIG / name)

    print("Figuras geradas em", FIG)
    print("CSV gerado em", csv_path)


if __name__ == "__main__":
    main()
