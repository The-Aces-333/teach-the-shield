# Paper (LaTeX draft)

- `main.tex`: the paper. The **method** and the experimental setup are written from
  the code and from `docs/research_log.md`. What is missing is marked:
  - `\todo{...}` (red): text you have to write or decide.
  - `\tbd{...}` (blue): numbers that come from the final experiments.
- `refs.bib`: references. **Check all of them** in Google Scholar ("Cite" button → BibTeX)
  before submitting; add any RL-in-Snake works you find.
- `figures/` and `tables/`: filled in with `update_results.py`. While they are missing, the PDF
  shows a grey "pending" box in their place, so you can compile right away.

## Updating results

```bash
python paper_analysis.py runs/exp/quick
python paper/update_results.py quick
```

## Compiling on Overleaf

1. Compress the `paper/` folder into a .zip.
2. On overleaf.com: *New Project* → *Upload Project* → upload the .zip.
3. Compiler: pdfLaTeX (default). Click *Recompile*.

Every time the results change, upload `figures/` and `tables/` again (or the whole .zip).
