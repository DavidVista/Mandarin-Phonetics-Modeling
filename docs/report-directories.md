# Report directories

New numerical reports and rendered figures belong under `project/outputs/`.
Directory names are configuration values or explicit CLI arguments, not paths
embedded in calculation or copying code. Run the commands below from `project/`.

| Product | Configuration / entry point | Recommended output |
|---|---|---|
| Local pipeline reports | `configs/local/experiment.*.json` | `outputs/local/` |
| Notebook pipeline reports | `configs/notebook/experiment.*.json` | `outputs/notebook/` |
| Unified geometry | `configs/final-report/geometry-unification.json` and explicit `--output` | `outputs/geometry-unified/` |
| Current training figures | `configs/visualization/training-current.toml` | `outputs/training-figures/figures/` |
| Archive-oriented atomic figures | `configs/visualization/figures.toml` | `outputs/rendered-figures/figures/` |
| Evaluation coverage | `phonetics coverage-report --input ... --manifest-sha256 ... --output ...` | `outputs/evaluation-coverage/` |
| Presentation inputs | `tools/copy_presentation_figures.py` | `presentations/talks/results-2026/figures/` |

TOML roots resolve relative to their configuration file. Unified input paths
resolve relative to the JSON `base`; CLI path overrides resolve relative to
the working directory. No particular drive, username or checkout directory is
required. Figure generation may override `--output-root`; unification and
coverage require explicit `--output`. New sealed report editions need new
destination names; these recommended names are not mutable aliases.

## Existing inputs and products

The workspace-level `archive/` remains an immutable input source. Some imported
additional runs and geometry results are under
`deliverables/notebook-generation-20261202/`; configurations retain these exact
input locations and provenance. This is historical input data, not a default
destination for new reports. Future explicitly prepared exports may use
`deliverables/`, but normal report generation does not require it.

Changing an output setting does not migrate old directories. Existing
`deliverables/training-figures-current`, `deliverables/figures-atomic-v2`, and
dated `outputs/geometry-unified-*` products remain usable through explicit
arguments. Historical manifests are never rewritten just to change a folder.

## Generate and copy

1. Render complete training figures using [training-figures.md](training-figures.md).
2. For fresh DIMSIM distribution assets, generate only the requests
   `dimsim-distributions,dimsim-overlap,dimsim-contributions` from
   `configs/visualization/figures.toml` with
   `python -m phonetics render-figures --config configs/visualization/figures.toml --only dimsim-distributions,dimsim-overlap,dimsim-contributions`.
3. Generate a new unified report if needed, or select an existing sealed edition
   explicitly. Coverage may also reuse an existing sealed report.
4. Copy from the chosen output directories using the example in
   [training-figures.md](training-figures.md). All sources must already exist;
   the copier does not execute rendering. It overwrites matching assets and
   leaves other destination files in place.

This convention changes future destinations only; no training, rendering,
report rebuilding, artifact moving or deletion occurs when editing configs.
