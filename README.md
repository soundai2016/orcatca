# OrcaTCA

**Killer whale detection across recording collections.**

| Model parameters | Trained models | Window duration | Sampling rate |
|:---:|:---:|:---:|:---:|
| **2.80M** | **36** | **5 s** | **16 kHz** |

[Download models & results](https://huggingface.co/soundai2016/orcatca) · [Recording archive](https://doi.org/10.25921/15ey-mh50)

## Explore windows

| Southern Resident | Humpback | Background |
|:---:|:---:|:---:|
| [![W184](docs/spectra/W184.png)](docs/audio/W184.wav) | [![W173](docs/spectra/W173.png)](docs/audio/W173.wav) | [![W022](docs/spectra/W022.png)](docs/audio/W022.wav) |

[Window player](docs/index.html) · [201-window atlas](data/window_index.html)

Click a spectrogram to listen to its five-second window.

## Download trained models

36 trained checkpoints span three held-out contributor groups, four training objectives and three random seeds. Download the models and experimental artifacts from [Hugging Face](https://huggingface.co/soundai2016/orcatca):

```bash
python -m pip install -U huggingface_hub
hf download soundai2016/orcatca --local-dir orcatca
```

## Results

| Held-out collection | Projected flags | Observed flags |
|---|---:|---:|
| Scripps | 0.69% | 8.07% |
| JASCO–ONC | 1.02% | 3.08% |

Southern Resident window recall increased from 43.2% to 77.4% under the 1% and 5% calibration rules. Both detected all six annotated bouts across five Scripps recordings. These are retrospective annotated-window results, not continuous-audio false-alarm rates or independent encounter guarantees.

```bash
python -m pip install -r requirements.txt
bash run.sh material
```

Outputs go to `material/`: `fig1.pdf` through `fig4.pdf`, `tables.json`,
`table_rows/table1.json` through `table3.json`, and
`table_rows/table_s1.json` through `table_s11.json`. The original eight JSON
summaries and full-precision source-table JSON are also included. No HTML is
generated. `material_manifest.json` records input hashes, numerical checks and
output hashes.

The bundled Liberation Sans 1.07.4 fonts are selected explicitly to reduce
layout differences across machines. Font licensing, source and distribution
provenance are under `assets/fonts/liberation-sans-1.07.4/`. Renderer versions
may still affect glyph placement; this does not change the plotted data.

The command uses the published plotting functions and the frozen paper data,
recomputes 23 derived tables and 374,880 threshold decisions, and checks 951
numeric table cells against the manuscript's printed precision. The descriptive
Table S1 separately records the pooling and cache-precision differences between
the manuscript wording and implementation. Unrounded values are in `rows`;
the manuscript precision is in `display_rows`. Missing values are `null`.

Generated material is replaced by default after all checks pass. Use
`bash run.sh material --no-overwrite` to refuse an existing nonempty output,
or `--out /path/to/material` for another location. Unrelated notes are retained.

### Rescore the level experiment

```bash
bash run.sh normalize --corpus /path/to/corpus results/normalized
# Or use saved arrays under fold00/ and fold02/:
bash run.sh normalize --signals /path/to/signals results/normalized
```

Without arguments, `normalize` uses `ORCATCA_CORPUS` or `ORCATCA_SIGNALS` if
exactly one is set; otherwise it shows the required inputs. It does not select
an arbitrary corpus. Rescoring requires the original frozen checkpoints and
audio or saved signals; paper material generation uses the distributed data.

## Train

Linux or WSL2, Python 3.12, two NVIDIA GPUs. The corpus must contain `Annotations.csv`.

```bash
conda create -n orcatca python=3.12 -y
conda activate orcatca
bash scripts/setup_cuda.sh
bash run.sh gpu-check
bash gpu_start.sh /path/to/corpus /path/to/new/workspace
cd /path/to/new/workspace
bash run.sh progress --watch
bash run.sh status
```

The launcher prepares data, tunes CUDA and trains four objectives (binary, fine, coarse, three-class), three held-out groups and seeds 17, 29, 43. Existing runs must resume with their original code and environment: `bash run.sh start --resume`. Do not initialize over an existing workspace.

## Read completed runs

| Directory | Content |
|---|---|
| `runs/<suite>/` | Frozen config, per-fit checkpoints, scores and metrics; evidence, acoustics and level tests |
| `state/` | Protocol, cache, job state and logs |
| `material/` | Paper Fig. 1–4, JSON tables and their validation manifest |
| `results/` | Other transfer analyses and rescoring outputs |
| `huggingface/` | Exported checkpoints and completed-run records |

## Export completed runs

Run in the completed training workspace, or add `--workspace /path/to/workspace`.
The exporter reads completed fits without retraining.

```bash
bash run.sh release \
  --name orcatca_20261209T043226Z_1d03f29c
```

The default target is `WORKSPACE/huggingface`. Existing generated
`best_models.tar.gz`, `training-results.zip`, `models.csv`, `README.md` and
`LICENSE` are replaced after all identity/receipt checks and compression succeed.
Other files in the release directory are retained. Use `--no-overwrite` to
refuse replacement, or `--out /path/to/release` to choose a different directory.
The recorded run name must match the paper's 36 checkpoint identities.

[License](LICENSE) · [Citation](CITATION.cff) · [Collection protocol](https://doi.org/10.1038/s41597-025-05281-5)
