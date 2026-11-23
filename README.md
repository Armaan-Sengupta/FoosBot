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
