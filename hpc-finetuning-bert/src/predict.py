#!/usr/bin/env python3
"""
Inferência com o modelo BERTimbau fine-tuned (LoRA).

Permite classificar novas solicitações técnicas interativamente
ou via linha de comando.
"""

import sys
import os
import torch
import argparse
from pathlib import Path

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from peft import PeftModel


# Configurações
MODEL_NAME = os.environ.get("BERTIMBAU_MODEL_PATH") or "neuralmind/bert-base-portuguese-cased"
NUM_LABELS = 4
LABELS = {
    0: "HARDWARE",
    1: "SOFTWARE",
    2: "REDE",
    3: "INFRAESTRUTURA"
}
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADAPTER_PATH = PROJECT_ROOT / "models" / "bertimbau-lora"
MAX_LENGTH = 128


def load_model(device):
    """Carrega o modelo base + adaptador LoRA."""
    print(f"Carregando modelo base: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()},
    )

    print(f"Carregando adaptador LoRA: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))

    model.to(device)
    model.eval()

    tokenizer_source = str(ADAPTER_PATH) if ADAPTER_PATH.exists() else MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)

    return model, tokenizer


def predict(text, model, tokenizer, device):
    """Faz predição para um único texto."""
    encoding = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors="pt"
    )

    encoding = {k: v.to(device) for k, v in encoding.items()}

    with torch.no_grad():
        outputs = model(**encoding)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        pred_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0, pred_id].item()

    return {
        "label": LABELS[pred_id],
        "label_id": pred_id,
        "confidence": confidence,
        "all_probs": {LABELS[i]: probs[0, i].item() for i in range(NUM_LABELS)}
    }


def interactive_mode(model, tokenizer, device):
    """Modo interativo para testar múltiplas entradas."""
    print("\n" + "="*60)
    print("MODO INTERATIVO - Classificador de Solicitações Técnicas")
    print("="*60)
    print("Digite uma solicitação (ou 'sair' para encerrar):")
    print("-"*60)

    while True:
        try:
            text = input("\n> ").strip()
            if text.lower() in ('sair', 'exit', 'quit', 'q'):
                print("Encerrando...")
                break

            if not text:
                continue

            result = predict(text, model, tokenizer, device)

            print(f"\n  Classificação: {result['label']}")
            print(f"  Confiança:     {result['confidence']:.2%}")
            print(f"  Probabilidades:")
            for label, prob in result['all_probs'].items():
                bar = "█" * int(prob * 20)
                print(f"    {label:15s} {prob:.2%} {bar}")

        except KeyboardInterrupt:
            print("\n\nEncerrando...")
            break
        except EOFError:
            break


def batch_mode(model, tokenizer, device, texts):
    """Processa múltiplos textos em lote."""
    print(f"\nProcessando {len(texts)} textos...\n")

    for i, text in enumerate(texts, 1):
        result = predict(text, model, tokenizer, device)
        print(f"{i}. [{result['label']}] ({result['confidence']:.2%}) {text[:80]}...")


def main():
    parser = argparse.ArgumentParser(
        description="Classificador de solicitações técnicas com BERTimbau + LoRA"
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="Texto(s) para classificar. Se omitido, entra no modo interativo."
    )
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Força modo interativo"
    )
    parser.add_argument(
        "-f", "--file",
        type=str,
        help="Arquivo com textos (um por linha) para classificar em lote"
    )

    args = parser.parse_args()

    # Verifica GPU
    if not torch.cuda.is_available():
        print("AVISO: GPU CUDA não disponível. Usando CPU (lento).")
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Verifica se adaptador existe
    if not ADAPTER_PATH.exists():
        print(f"ERRO: Adaptador LoRA não encontrado em {ADAPTER_PATH}")
        print("Execute o treinamento primeiro (src/train.py)")
        sys.exit(1)

    # Carrega modelo
    model, tokenizer = load_model(device)

    # Modo de operação
    if args.file:
        # Lê arquivo
        with open(args.file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        batch_mode(model, tokenizer, device, texts)

    elif args.text:
        # Textos da linha de comando
        batch_mode(model, tokenizer, device, args.text)

    else:
        # Modo interativo
        interactive_mode(model, tokenizer, device)


if __name__ == "__main__":
    main()