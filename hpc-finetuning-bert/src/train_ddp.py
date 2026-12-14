#!/usr/bin/env python3
"""
Fine-tuning distribuído do BERTimbau com LoRA (DDP via torchrun).

O Trainer do Hugging Face inicializa o processo distribuído automaticamente
quando detecta as variáveis do torchrun (NCCL em GPU, Gloo em CPU), incluindo
DistributedSampler e sincronização de gradientes. Por isso este script apenas
reaproveita o fluxo de treinamento de src/train.py:

    torchrun --standalone --nproc_per_node=2 src/train_ddp.py
"""

from train import main


if __name__ == "__main__":
    main()