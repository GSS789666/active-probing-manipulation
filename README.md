# Active probing in robotic manipulation

**When does an extra image help a robot decide what to test?** A test lift can reveal whether a grasp will hold. It can also shift the workpiece enough to spoil the final placement. These experiments track both effects in MuJoCo, from the first RGB-D observations through release between two guides.

Companion code for *How Contact-Induced Disturbance Changes the Value of Visual Information in Robotic Manipulation*, by Shengshuo Gong and O. O. Varlamov.

This repository implements **Study VI**, the independent replication and mixed-controller evaluation. It includes the simulator, feature generation, policy fitting, paired statistical analysis and trajectory checks. All experiments use simulated robots.

## Choose a reproduction path

| Goal | Command after setup | Inputs |
| --- | --- | --- |
| Check rendering and contact dynamics | `python reproduce.py smoke` | Code only, working OpenGL |
| Recompute the main comparisons from scratch | `python reproduce.py simulate` | Code only, working OpenGL |
| Refit the models and replay recorded outcomes | `python reproduce.py replay --archive ../Research_Materials.zip` | Companion archive, no rendering |
| Check existing output tables | `python reproduce.py compare` | Local `results/primary.csv` and `results/summary.csv` |

The repository is self-contained for simulation. The optional **Research_Materials.zip** is part of the manuscript's accompanying materials and is distributed separately. It also contains Studies I–V, the local analysis plan and the programs used to draw the manuscript figures. No model downloads, robot hardware or cloud services are required.

## Setup

The reference runs used **Python 3.11.9 on Windows x64**. Direct dependencies are pinned in [requirements.txt](requirements.txt). Use a clean virtual environment and run commands from the repository root.

```bash
git clone https://github.com/GSS789666/active-probing-manipulation.git
cd active-probing-manipulation
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

If activation is disabled, use `.\.venv\Scripts\python.exe` in place of `python` throughout.

**Linux with Python 3.11**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Rendering requires an OpenGL context. On a headless Linux machine with an EGL driver, try `export MUJOCO_GL=egl` before the smoke test. The Linux instructions are provided for portability. Windows is the tested reference platform.

## Run the experiments

### 1. Check the simulator

```bash
python reproduce.py smoke
```

The test reconstructs training job 0044 from Figure 1. Both grasps lift the block, but only the centered probe preserves successful placement. A second layout checks the visual and tactile feature dimensions and reintegrates 12 trajectories across three guide gaps. Expected output is `Smoke test passed (two layouts, 12 trajectory checks).` This test leaves the results directory untouched.

### 2. Run one of the two workflows

**From source** — Generate 1,536 training layouts and 4,096 evaluation layouts. Four simulation workers are used by default. Choose a lower count on a memory-constrained machine.

```bash
python reproduce.py simulate --workers 4
```

**From recorded outcomes** — Place the companion ZIP next to the repository or substitute its actual path. This route reads only `revision/results/train_features.csv.gz` and `revision/results/revision.jsonl`. It fits the models locally and reconstructs policy choices. No archived estimator is loaded.

```bash
python reproduce.py replay --archive ../Research_Materials.zip
```

Both workflows use seed 193 for the main analysis, limit numerical libraries to one thread per process and check five mean contrasts and four loss totals. All generated files go under `results/`. Keep separate checkouts for independent runs. The runner refuses to replace conflicting inputs. Replaying in the same checkout refits models and overwrites derived tables.

### 3. Optional extended verification

Once the two inputs exist, the following command reuses them. It refits all five seeds (193, 37, 71, 113, 241), computes simultaneous intervals, checks 81,920 policy–job records and reintegrates 3,072 trajectories for 256 sampled jobs.

```bash
python reproduce.py replay --full --workers 4
```

You can also add `--full` to the initial simulation or archive replay. To compare existing tables without fitting again, run `python reproduce.py compare`.

## Read the results

Each of **256 queues** contains 16 jobs. The exact-budget policies acquire the same six extra views and assign six test lifts. The early policy fixes its probe list before reading those views. The late policy can redirect probes after reading them. Both use the new observations for execution. A failure costs five units, a missed feasible placement costs one, and probe strikes incur a separate five-unit penalty. Lower loss is better.

### Primary contrasts · Table 2

The timing effect is updated-clearance loss minus initial-clearance loss. The interaction subtracts the centered timing effect from the broad-offset timing effect. The reference fixture has a 94 mm guide gap and a 2 mm scoring tolerance.

| Key in `primary.csv` | Contrast | Mean loss difference per job | Marginal 95% paired interval |
| --- | --- | ---: | ---: |
| `interaction94` | Broad minus centered interaction at 94 mm | +0.05225 | [0.02686, 0.07739] |
| `gap98vs94` | Interaction at 98 mm minus interaction at 94 mm | +0.02075 | [0.00732, 0.03418] |
| `early` | Late split minus early split | 0.00000 | [−0.00781, 0.00854] |
| `net` | Late split minus direct regression | +0.00464 | [−0.00049, 0.01050] |
| `analytic` | Late split minus analytical retention | +0.01514 | [0.00732, 0.02368] |

The paired unit is the queue. [stats.py](exp/stats.py) uses 10,000 bootstrap draws and 10,000 sign flips, with Holm correction across the five primary tests. The last three contrasts compare policies in mixed-width queues. Equal observed loss for the two split policies does not establish equivalence.

### Mixed-controller losses · Table 3

| Method in `summary.csv` | Total loss over 4,096 jobs | Probes retained after screening |
| --- | ---: | ---: |
| Early split · `early` | 763 | 972 |
| Late split · `split` | 763 | 1,095 |
| Direct regression · `net` | 744 | 1,084 |
| Analytical retention · `analytic` | 701 | 1,140 |

Each method initially schedules 1,536 probes. The clearance screen cancels probes that cannot change the terminal action under the fixed rule. The code checks that screening preserves the resulting attempts and losses.

### Trace a result to the code

| Question | Implementation | Files under `results/` |
| --- | --- | --- |
| What did the cameras and gripper observe? | [Training features](exp/train_features.py), [paired simulation](exp/newtrial.py), [placement](exp/placement.py) | `train_features.csv.gz`, `revision.jsonl` |
| How are probes ranked? | [Cross-fitting](exp/estimate.py), [scheduling](exp/confirm.py), [analytical retention](exp/assessment.py) | `training.csv`, `decisions.csv.gz` |
| How did updating affect decisions and physical feasibility? | [Paired evaluation](exp/assessment.py) | `timing.csv`, `mechanism.csv`, `primary_queues.csv` |
| Which controller bands received probes? | [Policy evaluation](exp/assessment.py) | `bands.csv`, `summary.csv` |
| Did the trajectory audit pass? | [Independent replay](exp/check_revision.py), [simultaneous intervals](exp/simultaneous.py) | `verification.json`, `simultaneous.csv`, `seed_sensitivity.csv` with `--full` |

## Troubleshooting

- **Interrupted evaluation generation.** If the training table is complete and the JSONL file ends with a complete record, run `python exp/newtrial.py` to resume, then `python reproduce.py replay`. For a partial final record, start in a clean checkout.
- **Reference mismatch.** Check the Python and MuJoCo versions, renderer and fitted seed. A small change in rendered depth or contact dynamics can change a discrete action. Compare the archive replay and fresh simulation in separate directories to isolate the difference.
- **Reporting a discrepancy.** Include the commit ID, operating system, Python version, command, input source and first mismatching row. Keep assertions enabled and only load estimators fitted locally.

