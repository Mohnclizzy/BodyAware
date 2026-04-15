# CODEX_CONTEXT.md
# ==========================================
# This file is for ChatGPT Codex to read and understand
# this project so it can update Mario's Obsidian vault.
# ==========================================

## Who Is Mario

- GitHub: Mohnclizzy
- Email: mario4406p@gmail.com
- Interests: robotics, sim-to-real, embedded systems, self-modeling robots
- Hardware he owns: ESP32, BTS7960 motor drivers, servos, 3S LiPo
- CAD tool: FreeCAD
- He's building a combat/utility robot called **BeetleBot**

## What This Project Is

**BodyAware** is a simulation of Mario's BeetleBot robot that gives the robot
**proprioception** — the ability to know its own body. The robot builds and
maintains an internal model of itself, predicts what will happen when it acts,
and detects when its body has changed (motor degradation, added weight, surface
changes). It then re-identifies its own parameters automatically.

This is a sim-first approach: everything runs in PyBullet physics simulation
before being deployed to real hardware (ESP32).

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   BeetleBotSim                      │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────┐ │
│  │  PyBullet     │  │  Simulated   │  │  Forward  │ │
│  │  Physics      │──│  Sensors     │──│  Model    │ │
│  │  (ground      │  │  (IMU,wheel  │  │  (robot's │ │
│  │   truth)      │  │   velocity,  │  │   self-   │ │
│  │              │  │   noise+delay)│  │   belief) │ │
│  └──────────────┘  └──────────────┘  └─────┬─────┘ │
│                                            │       │
│                                    ┌───────▼─────┐ │
│                                    │   Body      │ │
│                                    │  Awareness  │ │
│                                    │  (predict → │ │
│                                    │   compare → │ │
│                                    │   detect →  │ │
│                                    │   adapt)    │ │
│                                    └─────────────┘ │
└─────────────────────────────────────────────────────┘
```

## Key Technical Decisions (document these in Obsidian)

1. **Batch Least-Squares SysID over gradient descent**
   - Gradient methods drifted and were unstable
   - Batch LS with a rolling window of 120 (cmd, wheel_vel) pairs converges
     in ~3 seconds and stays stable with no drift
   - Fits: `K = dot(cmds, vels) / dot(cmds, cmds)` — simple linear regression

2. **Per-wheel independent fitting**
   - Left and right motor gains (K_left, K_right) are identified separately
   - This decouples them so a degraded left motor doesn't corrupt K_right

3. **State anchoring after each prediction**
   - After predict→compare, the forward model's internal velocity state is
     reset to match measured reality
   - Without this, prediction errors compound across timesteps and the model
     diverges

4. **Pure prediction (no state mutation)**
   - `predict()` does NOT mutate the model's internal state
   - This means the prediction reflects only the K parameters, not accumulated
     drift, giving clean error signals for adaptation

5. **Anomaly detection via prediction error patterns**
   - Heading error >> velocity error → motor asymmetry
   - Velocity error >> heading error → mass/friction change
   - Both high → general body change

## Files

| File | Purpose |
|------|---------|
| `sim.py` | Main simulation: physics, sensors, forward model, body awareness, dashboard, scenarios |
| `beetlebot.urdf` | Robot model: chassis, 2 wheels, caster ball, flipper arm |
| `CODEX_CONTEXT.md` | This file (for Codex to read) |

## The Robot's Real Hardware (for Obsidian notes)

- **MCU**: ESP32
- **Motor drivers**: 2x BTS7960 (H-bridge, PWM control, current sense pin)
- **Motors**: 2x DC gear motors (differential drive)
- **Flipper**: 1x servo on a revolute joint
- **Chassis**: Custom FreeCAD design (`beetlebot_chassis.step`)
- **Flipper**: Custom FreeCAD design (`beetlebot_flipper.step`)
- **Battery**: 3S LiPo (11.1V nominal)
- **Wiring**: KiCad schematic exists in `ROBOT_WIRING_FILES/`

## Results (verified in simulation)

| Scenario | K_left est (true) | K_right est (true) | Convergence |
|----------|-------------------|---------------------|-------------|
| Baseline | 15.0 (15.0) | 15.0 (15.0) | immediate |
| Left motor 50% | 7.7 (7.5) | 15.0 (15.0) | ~3 seconds |
| Restored | 14.9 (15.0) | 15.1 (15.0) | ~4 seconds |
| Left 40%, Right 80% | 6.1 (6.0) | 12.0 (12.0) | ~5 seconds |
| Added 0.5kg mass | 14.85 (15.0) | 14.85 (15.0) | stable (mass doesn't change K) |
| Ice floor (friction=0.15) | 14.85 (15.0) | 14.85 (15.0) | recovers in ~4s |

## Obsidian Vault Update Suggestions

When updating Mario's Obsidian vault, create or update these notes:

### 1. `Projects/BeetleBot.md`
- Link to this repo
- Current status: sim-stage self-modeling works, hardware build in progress
- Hardware specs (ESP32, BTS7960, servos, LiPo)
- CAD files exist: chassis.step, flipper.step
- Wiring schematic exists in KiCad

### 2. `Projects/BodyAware - Self-Modeling Robot.md`
- What self-modeling means (robot knows its own body)
- The predict→compare→detect→adapt loop
- Key result: identifies motor degradation in 3 seconds, 1-2% accuracy
- Batch least-squares approach chosen over gradient descent (and why)
- Next steps: deploy to ESP32 with TFLite Micro or native C++

### 3. `Concepts/Proprioception in Robots.md`
- Proprioception = sensing your own body state
- Forward model: "when I do X, I expect Y"
- Prediction error = self-awareness signal
- Reference: Lipson et al. "Resilient Machines Through Continuous Self-Modeling"
- Mario's implementation: batch SysID on rolling window

### 4. `Concepts/System Identification (SysID).md`
- What SysID is: fitting model parameters from input/output data
- Methods tried: gradient descent (drifted), RLS (unstable), batch LS (works)
- Key formula: K = dot(cmd, vel) / dot(cmd, cmd)
- Online vs offline SysID
- Rolling window approach for continuous adaptation

### 5. `Concepts/Sim-to-Real Gap.md`
- The sim IS the robot's internal forward model
- Prediction error IS the sim-to-real gap
- Domain randomization for robustness
- Key insight: the robot bridges its own sim-to-real gap continuously

### 6. `Hardware/ESP32 Notes.md`
- Used for BeetleBot
- Interfaces: I2C (IMU), PWM (motors), ADC (current sense, voltage)
- Future: run forward model on ESP32 at 100Hz

### 7. `Hardware/BTS7960 Motor Driver.md`
- Dual H-bridge, handles high current
- Has current sense (IS) pin — important for torque estimation
- Dead zone typically 15-30/255 PWM
- Used in BeetleBot for differential drive

## How to Run the Sim

```bash
cd beetlebot_sim  # or wherever this repo is cloned
pip install pybullet numpy matplotlib
python sim.py
```

Controls: WASD drive, QE flipper, 1-4 trigger scenarios, SPACE pause.
Auto-drives a figure-8 and cycles through scenarios if you don't touch anything.

## Dependencies

- Python 3.10+
- pybullet
- numpy
- matplotlib (for dashboard)

## Next Steps (for Mario's roadmap)

1. Add IMU (MPU6050) to real BeetleBot
2. Wire BTS7960 current sense to ESP32 ADC
3. Port forward model + batch LS to C++ on ESP32
4. Run real SysID on the physical robot
5. Compare sim predictions vs real measurements
6. Close the sim-to-real loop
