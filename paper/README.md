# Manuscript source (IEEE Transactions on Vehicular Technology)

`main_tvt.tex` uses the official `IEEEtran` class (`\documentclass[journal]{IEEEtran}`).
Compile on Overleaf (IEEE Transactions template) or locally with `IEEEtran.cls` from the IEEE Template Selector:

```bash
pdflatex main_tvt.tex && pdflatex main_tvt.tex
```

* `part1.tex` – Introduction, Related work, System model, Proposed scheme
* `part2.tex` – Baselines and set-up
* `part3.tex` – Results, Ablation/OOD, Guarantee audit, Discussion, Conclusion
* `table*.tex` – result tables (layout-adjusted copies of `paper/generated/`, which `experiments/make_tables.py` regenerates)
* `bib_ieee.tex` – IEEE-style references (produced by `ieee_refs.py`); `references_verified.md` – Crossref check log
* `figs/` – Figs. 1–4 (PDF for LaTeX, PNG previews)
