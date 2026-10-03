# Autonomous Foosball Table - System Architecture & Block Diagram

This document outlines the end-to-end electromechanical and software system architecture for the autonomous 2-DoF foosball table capstone project.

---

## 1. System Block Diagram (Mermaid UML)

```mermaid
graph TB
    subgraph D1["Domain 1: Simulation & Sim2Real Pipeline (Offline / Training Scope)"]
        SIM_ENV["Physics Simulator\n(MuJoCo)"]
        DYNAMIC_MODEL["Table & Ball Dynamics\n(Friction, Restitution, Contact)"]

        subgraph RL_TRAIN["Policy Training Loop"]
            POLICY_OPT["RL Agent Training\n(PPO / SAC Engine)"]
            DR["Domain Randomization\n(Noise, Latency, Surface Variability)"]
        end

        SYS_ID["System Identification Engine\n(Real Telemetry vs Sim Alignment)"]

        SIM_ENV --> DYNAMIC_MODEL --> DR --> POLICY_OPT
        SYS_ID -. Refines Dynamics .-> DYNAMIC_MODEL
    end

    subgraph D2["Domain 2: Perception Subsystem (Input)"]
        subgraph VISION_PIPE["Vision Pipeline (PC)"]
            CAM_HW["Camera\n(High FPS / Global Shutter)"]
            FRAME_IN["Frame Ingestion & Calibration"]
            TRACKER["Entity Tracker\n(Ball & Rod Detection / Filter)"]
            STATE_EST["State Estimator\n(Position, Velocity, Spin Vector)"]

            CAM_HW -->|Raw Video Stream| FRAME_IN
            FRAME_IN --> TRACKER --> STATE_EST
        end
    end

    subgraph D3["Domain 3: High-Level Intelligence Engine (PC)"]
        subgraph DECISION_LAYER["Dual Control Strategy"]
            RL_NODE["RL Policy Inference Engine\n(ONNX / C++ Executable Runtime)"]
            CLASSICAL_NODE["Classical Controller\n(PID / LQR / Trajectory Intercept)"]
            MODE_SWITCH["Control Mode Switch / MUX\n(RL / Classical / Manual Mode)"]
            CTRL_MGR["Control Manager & Telemetry Switch"]
        end

        SAFETY_MONITOR["Kinematic Safety & Soft-Limits"]

        POLICY_OPT -- Deployed Policy Model --> RL_NODE

        STATE_EST -->|System State Vector| RL_NODE
        STATE_EST -->|System State Vector| CLASSICAL_NODE

        RL_NODE -->|Target Actions| MODE_SWITCH
        CLASSICAL_NODE -->|Target Actions| MODE_SWITCH
        CTRL_MGR -->|Select Mode Signal| MODE_SWITCH

        MODE_SWITCH --> SAFETY_MONITOR
    end

    subgraph D4["Domain 4: Real-Time Embedded Control (Deterministic Command Execution)"]
        subgraph MCU_EXEC["Motion Controller (MCU / FPGA / RTOS)"]
            COMMAND_DEC["Command Decoder & Watchdog"]
            TRAJ_GEN["Trajectory & S-Curve Generator\n(Accel Limits)"]
            CLOSED_LOOP["Acceleration Control Loop"]

            COMMAND_DEC --> TRAJ_GEN --> CLOSED_LOOP
        end

        SAFETY_MONITOR -->|Target Goal State Commands| COMMAND_DEC
    end

    subgraph D5["Domain 5: Electromechanical Infrastructure (TBD Hardware Subsystems)"]
        subgraph ELEC_INFRA["Power & Distribution Architecture (TBD)"]
            MAIN_PSU["Primary DC Power Supply\n(Sized per Motor Selection)"]
            LOGIC_REG["Logic Voltage Regulation"]
            E_STOP["Hardware E-Stop Circuit"]
        end

        subgraph ACTUATION_SUBSYS["Actuation Subsystem (TBD)"]
            DRIVERS["4x Dual-Axis Motor Drivers\n(Protocol / Interface TBD)"]
            ROT_MOTOR["Rotation Actuators\n(Sizing & Type TBD)"]
            LIN_MOTOR["Linear Actuators\n(Sizing & Mechanism TBD)"]
            SENSORS_FEEDBACK["Position/Homing Feedback\n(Encoders / Limit Switches TBD)"]

            DRIVERS -->|Phase Current| ROT_MOTOR
            DRIVERS -->|Phase Current| LIN_MOTOR
        end
    end

    %% Execution & Signal Flow
    CLOSED_LOOP -->|Step / Dir / Bus PWM| DRIVERS
    SENSORS_FEEDBACK -->|Feedback Signals| CLOSED_LOOP
    CLOSED_LOOP -. Telemetry Data .-> SYS_ID

    %% Power Flow
    MAIN_PSU --> LOGIC_REG
    MAIN_PSU --> DRIVERS
    E_STOP -. Hard Cutoff .-> MAIN_PSU
    LOGIC_REG -. Low-Voltage Logic Power .-> MCU_EXEC
    LOGIC_REG -. Low-Voltage Logic Power .-> CAM_HW
```

## Domains → repo

| Domain | Repo home |
|---|---|
| 1 Simulation & Sim2Real | `software/sim/` |
| 2 Perception | `software/perception/` |
| 3 High-level intelligence | `software/control/` |
| 4 Real-time embedded | `firmware/` |
| 5 Electromechanical | `elec/`, `mech/` |
| PC ↔ MCU protocols | `software/bridge/` |
