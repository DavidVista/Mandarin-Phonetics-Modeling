# Evaluation coverage report

`coverage-report` reads a sealed `syllable_geometry_evaluation` bundle. It
verifies the manifest pin and artifacts, excludes configured forms, and counts
occurrences and unique characters separately for each tone-labelled syllable.
Zero-initial occurrences are already excluded by the evaluation bundle.
This describes data coverage before model-specific UNK filtering.

From `project/`, with the project's dependencies available:

```powershell
$env:PYTHONPATH = (Resolve-Path "src").Path
python -m phonetics coverage-report --input "../archive/2026-11-25/notebook/project/evaluation-bundles/bilstm" --manifest-sha256 8995994dd712eed2525cefae6f659efa53054abe948958ea5d1c7a04de699b62 --output "outputs/evaluation-coverage"
```

Paths can be absolute or relative to the working directory. The output must be
a new directory separate from the input; existing reports are never replaced.
`--font-scale 1.3` scales fonts through the shared visualization protocol.

Products: `coverage.html`, two PNG/EPS figures and their metadata, `coverage.csv`
with inclusive threshold curves, `threshold-summary.csv`, `syllables.csv`,
`provenance.json`, and a sealed report manifest. Thresholds >10 occurrences,
at least 2/3 characters, and the joint >10/at least 3 condition are included.
Percentages use the retained population after configured exclusions as their
denominator; characters shared by several readings are counted per reading.

Figures use the central style and registry. Scientific threshold labels are
enabled for the whole invocation; publication titles remain in the HTML.
No training, extraction or inference is performed.
