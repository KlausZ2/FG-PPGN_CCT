# Overleaf Paper Package

This directory contains the LaTeX version of `paper_writing copy.md`.

## Contents

- `main.tex`: the paper source, including the bibliography.
- `figures/`: PDF figures referenced by the paper.
- `README.md`: compilation and upload instructions.

## Compile locally or on Overleaf

1. Upload `paper_writing_copy_overleaf.zip` to Overleaf as a new project, or upload this directory while preserving the `figures/` subdirectory and relative paths.
2. Set `main.tex` as the main document.
3. Select **pdfLaTeX** as the compiler.
4. Replace `Anonymous Authors` in `main.tex` with the final author list before submission.
5. Compile twice to resolve all cross-references.

The bibliography is embedded in `main.tex`, so BibTeX or Biber is not required.
