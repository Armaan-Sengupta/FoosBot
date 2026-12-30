# Autonomous Foosball Table

The beginning of an autonomous foosball table. Complete domination. 

## Repository layout

```text
foosball/
├── docs/           # System design, interfaces, reports, presentations
├── mech/           # CAD, drawings, mechanical BOM
├── elec/           # Schematics, PCB, harness, power
├── firmware/       # MCU / real-time embedded
├── software/
│   ├── sim/        # MuJoCo + RL simulation
│   ├── control/    # High-level control / policy runtime
│   ├── perception/ # Camera / ball tracking
│   └── bridge/     # PC ↔ firmware protocols
└── tools/          # Cross-cutting scripts and sizing/analysis utilities
```


## Current contents

| Path | What |
|---|---|
| [`software/sim/`](software/sim/) | MuJoCo Gymnasium env, RL training, eval, sim-to-real stubs |
| [`tools/`](tools/) | Motor sizing scripts (`motor_sizing.py`, `motor_sizing_linear.py`) |
| [`docs/`](docs/) | System architecture diagram and shared interfaces |
| [`cad/`](cad/) | SolidWorks parts, assemblies, and mesh exports (Git LFS) |

## CAD and Git LFS

SolidWorks files and the CAD/mesh exports committed next to them (STEP/STP, STL, IGES, 3MF, plus templates, library features, and eDrawings) are stored with [Git LFS](https://git-lfs.com). Patterns are in [`.gitattributes`](.gitattributes) and match upper- and lower-case extensions.

On each machine, install the filters once before you clone or commit CAD:

```bash
git lfs install
```

LFS stores each save as a whole file and does not merge binaries. Agree who is editing a part or assembly before changing it. To claim a file, run `git lfs lock path/to/file.SLDPRT`, then `git lfs unlock path/to/file.SLDPRT` when you are done.

If a pull leaves a `.SLDPRT` or `.SLDASM` that SolidWorks will not open, the worktree still has the LFS pointer. Download the file bytes with `git lfs pull`.

## Quick start (sim)

**macOS / Linux:**

```bash
cd software/sim
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
python scripts/smoke_test.py
```

**Windows (PowerShell):**

```powershell
cd software/sim
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
python scripts/smoke_test.py
```

See [`software/sim/README.md`](software/sim/README.md) for training and evaluation commands.
