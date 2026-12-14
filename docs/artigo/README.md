# Artigo científico — Fine-tuning do BERTimbau com LoRA em HPC

Projeto LaTeX do artigo que documenta o experimento de fine-tuning do BERTimbau
Base com LoRA em cluster HPC (Slurm + Spack), com resultados medidos no job
27589.

## Arquivos

```text
docs/artigo/
├── main.tex            # preâmbulo, título, resumo e \input das seções
├── references.bib      # referências BibTeX (estilo ieeetr)
├── artigo.pdf          # PDF final compilado (versionado no git)
├── sections/           # introdução, fundamentação, metodologia, resultados, discussão, conclusão
├── figures/            # diagrama TikZ, curvas/gráficos PDF/PNG e matrizes de confusão
├── data/               # curvas_treinamento.csv derivado do log do job 27589
├── scripts/            # make_figures.py (gera figuras e CSV a partir dos resultados)
├── build/              # temporário de compilação (ignorado)
└── .gitignore
```

## Como regenerar as figuras e compilar

```bash
cd /home/william.vianna/spack/env-skill-fine-tuning2

# 1. Figuras e CSV a partir de hpc-finetuning-bert/results/ (job 27589)
/usr/bin/python3 docs/artigo/scripts/make_figures.py

# 2. Compilar (latexmk + pdflatex + bibtex)
cd docs/artigo
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex

# 3. Copiar o PDF final para a raiz do artigo (arquivo versionado)
cp build/main.pdf artigo.pdf
```

## Observações sobre o ambiente LaTeX do cluster

- TeX Live 2018 instalado sem `biber`, sem `biblatex`, sem `abntex2` e sem os
  arquivos de idioma do `babel` (apenas `nil.ldf`). Por isso o preâmbulo usa
  `article` + `lmodern` + `T1` (`\fontfamily{lmr}` antes de `fontenc`) e BibTeX
  clássico com o estilo `ieeetr`, com os nomes de elementos traduzidos por
  `\renewcommand` (`Resumo`, `Figura`, `Tabela`, `Referências`).
- Pacotes ausentes (`pgfplots`, `siunitx`, `multirow`, `cleveref`) não são
  usados; as figuras são PDF/PNG gerados por Matplotlib e o diagrama de fluxo
  usa TikZ (disponível).
- Os dados numéricos do artigo vêm de `hpc-finetuning-bert/results/`
  (`metrics.json`, `evaluation_results.json`, `confusion_matrix_*.png`) e do log
  `hpc-finetuning-bert/results/slurm-27589.out`. Nenhum resultado foi inventado.

## Limitações declaradas no artigo

- Dataset didático de 120 amostras (40/40/40; 10 por classe).
- Linha de base original com cabeça de classificação não treinada.
- Job de duas GPUs (DDP) e job de fallback em CPU preparados, mas não executados.
- Sem coleta contínua de utilização/memória da GPU durante o treinamento.
- Autor sem afiliação informada: marcado `[AFILIAÇÃO A INSERIR]` no `main.tex`.
