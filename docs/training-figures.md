# Current training figures

`configs/visualization/training-current.toml` selects all eight BiLSTM and six
BERT training configurations used by the styled geometry report. It combines
the original archived runs with the four additional runs imported under
`deliverables/notebook-generation-20261202/runs`.

The existing training loader checks the experiment identity and seed inventory
within each architecture and verifies the saved artifacts as they are read.
Curves use mean and sample SD across complete seed sets; validation objective
plots also mark selected checkpoint epochs. Metrics that do not apply to an
objective are omitted with a diagnostic; they are not zero-filled.

Generate with the project dependencies available:

```powershell
$env:PYTHONPATH = (Resolve-Path "src").Path
python -m phonetics render-figures --config configs/visualization/training-current.toml
```

Run from `project/`. Output: `outputs/training-figures/figures/{bilstm,bert}-training/`.
Each curve has PNG, EPS and scientific metadata. Existing outputs require an
explicit `--overwrite`; no training or inference is executed.

Use these paths with `tools/copy_presentation_figures.py`:

```powershell
python tools/copy_presentation_figures.py `
  --report outputs/geometry-unified `
  --coverage outputs/evaluation-coverage `
  --bilstm-training outputs/training-figures/figures/bilstm-training `
  --bert-training outputs/training-figures/figures/bert-training `
  --dimsim-distribution outputs/rendered-figures/figures/dimsim-distribution `
  --output presentations/talks/results-2026/figures
```

The copy step replaces matching images but does not remove obsolete files.
The historical `figures.toml` remains an archive-oriented configuration.
Its `dimsim-*` requests can generate the distribution subset into the new output
root. See [report directories](report-directories.md) for migration: the example
copy command requires generated inputs at those paths and does not move or
regenerate any old products automatically. An existing dated geometry report
can still be passed explicitly with `--report`.
