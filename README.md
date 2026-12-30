# BodyAware

**Can a mobile robot tell when one of its motors gets weaker?** BeetleBot is a differential-drive robot in PyBullet. It learns the relationship between each motor command and the resulting wheel speed, then uses that model to predict how the chassis will move.

![BeetleBot and a simulated gain change. The estimated left motor gain follows a drop from 15 to 7.5 and the subsequent recovery.](docs/motor-gain.png)

In this run, both wheels receive the same command. At 3 seconds the left motor's gain drops by half. Five seconds later its estimate is **7.53**, close to the applied **7.50**. The right estimate stays near **15**. At 8 seconds the left motor recovers, and its estimate climbs back toward 15. Gains are in rad/s per unit command.

## Run the simulation

Use Python with a desktop display and Tk support for the interactive dashboard. From the repository root in a virtual environment, run

```bash
python -m pip install numpy matplotlib pybullet==3.2.7
python sim.py
```

The automatic drive cycle adds 0.5 kg at 5 seconds, halves left motor gain at 20 seconds, and reduces floor friction at 35 seconds. Each disturbance lasts 10 seconds of simulation time. Automatic recovery preserves the learned estimates.

Click the PyBullet window to give it keyboard focus. Press a number key to switch from automatic driving to manual control.

| Keys | Action |
| --- | --- |
| `1` / `2` / `3` | Add mass / halve left motor gain / reduce friction |
| `4` | Restore nominal conditions and reset the model |
| `W` / `S` and `A` / `D` | Drive forward / backward and turn left / right |
| `Q` / `E` | Raise / lower the flipper |
| Space | Pause / resume physics |

## Reproduce the motor experiment without a display

Run this Python example from the repository root with NumPy and PyBullet installed. It isolates one change by holding both commands at 0.7 throughout the run. The manual reset key would erase the estimate, so the example restores only the applied gain.

```python
import numpy as np
import pybullet as p
from sim import BeetleBotSim

np.random.seed(23)
robot = BeetleBotSim(gui=False)
try:
    robot.cmd_left = robot.cmd_right = 0.7
    for step in range(12 * 240):
        if step == 3 * 240:
            robot.scenario_degrade_motor("left", 0.5)
        if step == 8 * 240:
            robot.true_K_left = 15.0
        robot.step_simulation()
        if robot.step_count % 120 == 0:
            model = robot.forward_model
            print(f"{robot.step_count * robot.dt:4.1f} s  "
                  f"left {model.K_left:5.2f}  right {model.K_right:5.2f}")
finally:
    p.disconnect(robot.physics_client)
```

## How the estimate works

- **Prediction.** A first-order wheel model and differential-drive kinematics predict forward velocity and yaw rate. The physics engine steps at 240 Hz and the model updates at 60 Hz.
- **Identification.** Each wheel keeps up to 120 command and speed pairs. Every 30 model updates, a least-squares fit estimates gain as `sum(command × speed) / sum(command²)`. The next estimate averages the fit and the previous estimate. This smoothing accounts for the lag in the plot.
- **Monitoring.** The dashboard compares predicted and measured motion. Its anomaly labels are threshold-based heuristics. The gain fit runs independently, so a parameter change can be visible in the trace even when no alarm fires.

The simulation uses wheel and chassis state from PyBullet, with delay and synthetic gyro noise. Only the two wheel gains are fitted. Mass, friction and the motor time constant are not estimated.

[Simulation and estimator](sim.py) · [Robot geometry and joints](beetlebot.urdf)
