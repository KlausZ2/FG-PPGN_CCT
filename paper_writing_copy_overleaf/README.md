# ICML 2026 Camera-Ready Overleaf Package

This directory contains the ICML 2026 camera-ready LaTeX version of
`paper_writing copy.md`.

## Contents

- `main.tex`: the paper source, author metadata, and embedded bibliography.
- `icml2026.sty` and `icml2026.bst`: the ICML 2026 style and bibliography files.
- `algorithm.sty`, `algorithmic.sty`, and `fancyhdr.sty`: style dependencies
  distributed with the ICML template.
- `figures/`: PDF figures referenced by the paper.
- `README.md`: compilation and upload instructions.

The source uses `\usepackage[accepted]{icml2026}` so that the camera-ready
version displays the following authors:

- Hanzhe Zhang, University of California, Santa Barbara
  (`hanzhezhang@ucsb.edu`)
- Peng Li, University of California, Santa Barbara (`lip@ucsb.edu`)

## Compile locally or on Overleaf

1. Upload `paper_writing_copy_overleaf.zip` to Overleaf as a new project, or upload this directory while preserving the `figures/` subdirectory and relative paths.
2. Set `main.tex` as the main document.
3. Select **pdfLaTeX** as the compiler.
4. Compile twice to resolve all cross-references.

The bibliography is embedded in `main.tex`, so BibTeX or Biber is not required.
