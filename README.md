# EIAOAR

Effect of Inner Attack Optimization on Adversarial Robustness

CS 594, Modern Optimization for Data Analysis. Sanketh Sequeira and Meghana Nataraju.

We compare clean training, FGSM, random-start FGSM, PGD-3 and PGD-7 for one small
CIFAR-10 CNN. All are scored with PGD-50 under the same threat model
(L-infinity radius 8/255, pixels in [0, 1]). The study reports clean and robust
accuracy, the loss gap to a PGD-50 reference, training cost, and L2 and seed effects.

PGD-50 is a finite reference attack. It is not the exact inner maximum, and its
robust accuracy is empirical, not certified.

## Setup

Python 3.12. The final experiments ran on Windows with CUDA:

```powershell
python -m venv .venv
$projectPython = Join-Path $PWD '.venv\Scripts\python.exe'
& $projectPython -m pip install -r requirements.windows-cu126.lock.txt
& $projectPython -m pip install --no-build-isolation --no-deps -e '.[dev,analysis]'
```

macOS or Linux, enough for the tests, Week 3 checks and the offline audit:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,analysis]'
```

The Week 4 and Week 5 campaigns require CUDA. Keep the checkout out of
iCloud-synced folders. macOS can hide the editable-install `.pth` file there,
which causes `No module named eiaoar`.

## Tests

Run these before any experiment. Replace `.venv/bin/python` with `$projectPython` on Windows.

| Command | Covers |
| --- | --- |
| `.venv/bin/python -m pytest -q` | Unit tests, no dataset or GPU |
| `.venv/bin/python -m pytest -q -m integration` | Prepared CIFAR-10 |
| `.venv/bin/python -m pytest -q -m cuda` | CUDA machine |

## Data

```
.venv/bin/python -m eiaoar prepare-data --config configs/week2.yaml --download
.venv/bin/python -m eiaoar prepare-monitor
```

Only `--download` uses the network. Seed 594 splits the official training set into
45,000 training and 5,000 validation images. Seed 595 fixes the 256 validation images
used for monitoring. The 10,000 official test images are used for model inference
only by the Week 5 Evaluate phase.

## Pipeline

Each stage reads the previous stage's evidence directory. Use a new output directory each time.

| Stage | Command (PowerShell) |
| --- | --- |
| Week 2 clean baseline | `.\scripts\run_week2.ps1` |
| Week 3 checks and LR pilots | `.\scripts\run_week3.ps1 -BaselineCheckpoint <week2-best> -OutputDir <week3>` |
| Week 4 default-decay runs, seed 0 | `.\scripts\run_week4.ps1 -Week3RunDir <week3> -OutputDir <week4>` |
| Week 5 remaining runs and freeze | `.\scripts\run_week5.ps1 -Phase Train -Week4RunDir <week4> -OutputDir <week5>` |
| Week 5 official test scoring | `.\scripts\run_week5.ps1 -Phase Evaluate -OutputDir <week5>` |
| Week 6 audit and archive | `.\scripts\run_week6.ps1 -EvidenceDir <week5> -Week4RunDir <week4> -OutputDir <week6>` |

`scripts/run_week3.sh` is the macOS/Linux version of Week 3. Weeks 2 and 3 exit with
code 2 until the attack previews are inspected and recorded. Each script's header
gives the command.

Presets are in `configs/week3/` (`clean`, `fgsm`, `rfgsm`, `pgd7`). Their learning rate
is a placeholder that the pilots replace. Run one preset directly with:

```
.venv/bin/python -m eiaoar train-monitored --config configs/week3/fgsm.yaml --purpose pilot --learning-rate 0.05 --stop-epoch 5
```

### Restarting

- Week 3 pilots: add `-ResumePilots <pilot-suite-directory>`.
- Weeks 4 and 5: repeat the same command with `-Resume`.
- Resume refuses to continue if the source, configuration, manifests or environment changed.

### Verifying results without a GPU or CIFAR-10

Extract `EIAOAR_reproducibility.zip`. From its `source` directory, after setup:

```
.venv/bin/python -m eiaoar.week6 --audit-only --evidence-dir ../evidence --output-dir ../audit
```

The audit rebuilds the tables and figures from saved records and runs no test-set
inference. See [RUNBOOK.txt](RUNBOOK.txt) for details.

### Updated-proposal diagnostics

```
.venv/bin/python -m eiaoar.analysis.proposal_diagnostics collapse --history <week5>/validation_history.csv --output-dir <new>
.venv/bin/python -m eiaoar.analysis.proposal_diagnostics linearity --experiment-dir <run> --device cuda --output-dir <new>
```

`collapse` applies the 20-point, two-epoch flag. `linearity` measures the first-order
residual of each run's training attack on the 256 monitor images at every saved epoch.
Repeat `--experiment-dir` for each run under `experiments/`. Use the training GPU: random
starts depend on the device, and the summary reports how closely the replayed attack
matches the saved monitor. PGD-3 and 16/255 checkpoints are accepted only with their fixed
supplement settings. The reported linearity values were measured on a CPU, so methods with
random starts use different starts from the original GPU monitor.

### Supplement

`scripts/run_supplement.py` trains and scores PGD-3 (seed 0) and FGSM at 16/255 (seeds 0, 1
and 2) in a separate directory. These runs were made after the core test results were known.
Their settings were chosen on validation data. The 16/255 models are tested at 16/255.

## Experiment matrix

Twelve core runs, 20 epochs each, batch 128, SGD momentum 0.9, and tenfold learning-rate
drops after epochs 10 and 15. Initial rates come from five-epoch pilots over
{0.01, 0.05, 0.1}.

| Method | Attack step | Input gradients per batch | Initial LR | Seeds, L2 = 5e-4 | Seeds, L2 = 0 |
| --- | --- | --- | --- | --- | --- |
| Clean | none | 0 | 0.05 | 0 | - |
| FGSM | 8/255 | 1 | 0.05 | 0, 1, 2 | 0, 1, 2 |
| Random-start FGSM | 10/255 | 1 | 0.01 | 0, 1, 2 | - |
| PGD-7 | 2/255 | 7 | 0.01 | 0 | 0 |
| PGD-3 (supplement) | 4/255 | 3 | 0.05 | 0 | - |
| FGSM at 16/255 (supplement) | 16/255 | 1 | 0.05 | 0, 1, 2 | - |

- Run names are `<method>_<default|no_decay>_s<seed>`, for example `fgsm_no_decay_s1`.
- Clean checkpoints maximize accuracy on all 5,000 validation images. Adversarial
  checkpoints maximize PGD-50 robust accuracy on the 256 monitor images. Ties go to
  the earlier epoch.
- Final scoring uses PGD-50 with step 2/255 and three restarts. An image is robust only
  if the clean prediction and every attack candidate are correct.

## Artifacts

`runs/`, `data/` and checkpoints are not committed. A completed Week 5 directory holds:

| Path | Contents |
| --- | --- |
| `frozen/` | Selected checkpoints, resolved configs, sealed manifest |
| `final_test/` | Per-image test records for every run |
| `final_test_metrics.csv`, `main_comparison.csv` | All runs, and the four seed-0 controls |
| `seed_statistics.csv`, `l2_comparison.csv` | Seed spread and matched L2 pairs |
| `validation_history.csv`, `fgsm_drop_screen.json` | Per-epoch monitor and the drop screen |
| `cost_robustness.png`, `l2_pairs.png`, `validation_diagnostics.png` | Figures |

## Proposal commitments and implementation choices

**Committed in the proposal:** the four training methods, CIFAR-10 with a held-out test
set, the 8/255 threat model, the attack step sizes, weight-only L2 with no-decay
ablations, three FGSM seeds, and PGD-50 with three restarts for the final test.

**Implementation choices:** 32/64/128 convolution widths, a 128-unit hidden layer
(356,810 parameters), batch size 128, seeds, and monitor size.

**Changes made during the project:**

- The first CNN (`small_cnn_v1`) collapsed to constant predictions in many pilots.
  `small_cnn_v3` adds a non-affine LayerNorm before the hidden ReLU and uses gain-1
  initialization. All pilots were rerun with it.
- Pilot selection excludes checkpoints that predict a single class for all 256 monitor images.
- The method-specific learning rates mean the main comparison does not isolate the
  number of attack steps.

**Differences from the updated proposal:**

| Updated proposal | Completed study |
| --- | --- |
| 30 epochs, LR drops after 15 and 23 | 20 epochs, LR drops after 10 and 15 |
| PGD-3, one seed | Run as a supplement after the core test results |
| Local-linearity residual in the monitor | Not recorded during training; computed afterwards from saved checkpoints |
| Collapse flag: PGD-50 drop of at least 20 points within two epochs | Applied to saved histories: no adversarial run flagged. A second 10-point, three-epoch screen is also reported |
| FGSM at 16/255 if no 8/255 run is flagged | Run as a supplement; inconclusive because every run peaked below 20% robust accuracy |
