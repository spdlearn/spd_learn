# AGENTS.md

Guide for AI coding agents working **with** or **on** SPD Learn.

## What this is

SPD Learn is a pure PyTorch library for deep learning on symmetric positive
definite (SPD) matrices: covariance, correlation and connectivity matrices
from EEG, MEG, fMRI and other signals. Docs: https://spdlearn.org
(Markdown of any page: replace `.html` with `.md`; everything in one file:
https://spdlearn.org/llms-full.txt). Papers implemented:
https://spdlearn.org/papers.html.

To use the library in another project, load the agent skill in
`skills/spd-learn/SKILL.md` (`npx skills add spdlearn/spd_learn`).

## Layout

- `spd_learn/functional/` pure functions (matrix functions with custom autograd,
  Riemannian distances, means, exp/log maps). Re-exports pyRiemann's Array API ops.
- `spd_learn/modules/` layers (`BiMap`, `ReEig`, `LogEig`, `CovLayer`,
  Riemannian batch norms, ...), built on `functional`.
- `spd_learn/models/` published architectures (`SPDNet`, `TSMNet`,
  `TensorCSPNet`, ...), built on `modules`. Every model cites its paper with
  `:cite:` in the docstring; keep that, the docs papers table is generated from it.
- `docs/source/` Sphinx docs; `examples/` sphinx-gallery scripts;
  `tests/` pytest suite.

## Commands

```bash
pip install -e ".[tests,docs]"
pytest tests/ -q                       # unit tests
pre-commit run --all-files             # ruff, codespell, sphinx-lint, ...
make -C docs html-noplot               # docs without running the gallery
python docs/check_seo.py docs/build/html   # SEO / discoverability guard
```

## Conventions

- New model or layer: numpydoc docstring whose first line names the method,
  a `:cite:p:` key for its paper added to `docs/source/references.bib`, an
  entry in `docs/source/api.rst`, and tests in `tests/`.
- Keep inputs and outputs SPD; regularize before eigen-decompositions and
  test gradients in float64.
- BSD-3-Clause license header on new files.
