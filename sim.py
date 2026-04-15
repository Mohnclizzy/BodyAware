# -*- coding: utf-8 -*-
"""
BeetleBot Self-Modeling Simulation
===================================
A differential-drive robot that builds and maintains an internal model
of its own body. It predicts the consequences of its own actions, detects
when reality diverges from prediction, and re-identifies its own parameters.

Controls (during PyBullet GUI):
    W/S     - forward / backward
    A/D     - turn left / right
    Q/E     - flipper up / down
    1       - scenario: add mass to chassis
    2       - scenario: degrade left motor (50% power)
    3       - scenario: change ground friction (ice)
    4       - scenario: restore everything to normal
    SPACE   - pause / resume
"""

import pybullet as p
import pybullet_data
import numpy as np
import time
import math
from collections import deque


# =============================================================================
#  SIMULATED SENSORS — what the real ESP32 would read from IMU + current sense
# =============================================================================

class SimulatedSensors:
    """Reads ground-truth physics and adds realistic noise/delay,
    mimicking what an MPU6050 + BTS7960 current sense would give."""

    def __init__(self, robot_id, wheel_joints, noise_gyro=0.005, noise_accel=0.02, delay_steps=2):
        self.robot_id = robot_id
        self.wheel_joints = wheel_joints  # (left_idx, right_idx)
        self.noise_gyro = noise_gyro
        self.noise_accel = noise_accel
        self.delay_steps = delay_steps
        self._buffer = deque(maxlen=delay_steps + 1)

    def read(self):
        """Return a sensor reading dict, delayed and noisy."""
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        vel, ang_vel = p.getBaseVelocity(self.robot_id)
        euler = p.getEulerFromQuaternion(orn)

        # Read wheel joint velocities
        left_state = p.getJointState(self.robot_id, self.wheel_joints[0])
        right_state = p.getJointState(self.robot_id, self.wheel_joints[1])

        reading = {
            "pos": np.array(pos),
            "euler": np.array(euler),          # roll, pitch, yaw
            "gyro": np.array(ang_vel) + np.random.normal(0, self.noise_gyro, 3),
            "accel": np.array(vel) + np.random.normal(0, self.noise_accel, 3),
            "linear_vel": np.array(vel),
            "wheel_vel_left": left_state[1],   # joint velocity (rad/s)
            "wheel_vel_right": right_state[1],
        }

        self._buffer.append(reading)

        # Return delayed reading
        if len(self._buffer) > self.delay_steps:
            return self._buffer[0]
        return reading

    def read_motor_currents(self, joint_indices):
        """Simulate current sense from BTS7960 IS pin.
        Torque ≈ Kt * current, so current ∝ applied torque."""
        currents = []
        for j in joint_indices:
            _, _, _, applied_torque = p.getJointState(self.robot_id, j)
            # Add noise + scale to mA-like units
            current = abs(applied_torque) * 100 + np.random.normal(0, 5)
            currents.append(max(0, current))
        return currents


# =============================================================================
#  FORWARD MODEL — the robot's internal self-model
# =============================================================================

class ForwardModel:
    """The robot's belief about its own body.
    Predicts: 'if I send motor commands [L, R] in state S, what happens next?'

    Uses batch least-squares over a rolling window of (command, measurement) pairs
    to fit motor gains K_left and K_right. This is real system identification:
    the robot collects data about its own behavior and fits a model to it.

    The model is:  measured_vel ≈ r/2 * (K_L * cmd_L + K_R * cmd_R)
                   measured_omega ≈ r/wb * (K_L * cmd_L - K_R * cmd_R)
    which rearranges to a linear system we solve with least squares."""

    def __init__(self, window_size=120):
        # --- Learnable body parameters (the robot's self-image) ---
        self.K_left = 15.0          # left motor gain (rad/s per unit command)
        self.K_right = 15.0         # right motor gain
        self.tau = 0.15             # motor time constant (seconds)
        self.wheel_base = 0.16     # distance between wheels (meters)
        self.wheel_radius = 0.035  # wheel radius (meters)
        self.damping = 0.01        # friction/damping coefficient

        # --- Internal velocity state ---
        self.vel_left = 0.0
        self.vel_right = 0.0

        # --- Rolling data window for batch SysID ---
        self.window_size = window_size
        self.data_left = deque(maxlen=window_size)   # (cmd, wheel_vel) pairs
        self.data_right = deque(maxlen=window_size)
        self.refit_interval = 30   # re-fit every N samples
        self.sample_count = 0

    def predict(self, cmd_left, cmd_right, dt):
        """Predict next body state given motor commands.
        Does NOT mutate internal state — pure prediction."""
        target_vl = self.K_left * cmd_left
        target_vr = self.K_right * cmd_right
        alpha = 1.0 - math.exp(-dt / max(self.tau, 0.01))

        pred_vl = self.vel_left + (target_vl - self.vel_left) * alpha
        pred_vr = self.vel_right + (target_vr - self.vel_right) * alpha

        pred_vl *= (1.0 - self.damping)
        pred_vr *= (1.0 - self.damping)

        # Differential drive kinematics
        v = self.wheel_radius * (pred_vl + pred_vr) / 2.0
        omega = self.wheel_radius * (pred_vl - pred_vr) / self.wheel_base

        return {
            "forward_vel": v,
            "omega": omega,
            "vel_left": pred_vl,
            "vel_right": pred_vr,
        }

    def anchor_state(self, measured_vel, measured_omega):
        """Anchor internal state to measurements after prediction+comparison."""
        r = self.wheel_radius
        wb = self.wheel_base
        self.vel_left = measured_vel / r + measured_omega * wb / (2 * r)
        self.vel_right = measured_vel / r - measured_omega * wb / (2 * r)

    def record_and_refit(self, cmd_left, cmd_right, sensor_reading):
        """Record a data point and periodically refit K_left, K_right.

        The model: the motor controller commands a target velocity of K*cmd,
        so at steady state:  actual_wheel_vel ≈ K * cmd
        We fit K_left and K_right separately from (cmd, wheel_vel) pairs."""

        wl = sensor_reading["wheel_vel_left"]
        wr = sensor_reading["wheel_vel_right"]

        if abs(cmd_left) > 0.05:
            self.data_left.append((cmd_left, wl))
        if abs(cmd_right) > 0.05:
            self.data_right.append((cmd_right, wr))
        self.sample_count += 1

        if self.sample_count % self.refit_interval == 0:
            self._refit_K()

    def _refit_K(self):
        """Fit K_left and K_right: wheel_vel = K * cmd (simple linear regression)."""

        # Fit K_left
        if len(self.data_left) >= 20:
            cmds = np.array([c for c, _ in self.data_left])
            vels = np.array([v for _, v in self.data_left])
            # K = (cmd . vel) / (cmd . cmd)  — projection
            denom = np.dot(cmds, cmds)
            if denom > 0.01:
                new_K = np.dot(cmds, vels) / denom
                new_K = np.clip(new_K, 2.0, 40.0)
                self.K_left = 0.5 * new_K + 0.5 * self.K_left

        # Fit K_right
        if len(self.data_right) >= 20:
            cmds = np.array([c for c, _ in self.data_right])
            vels = np.array([v for _, v in self.data_right])
            denom = np.dot(cmds, cmds)
            if denom > 0.01:
                new_K = np.dot(cmds, vels) / denom
                new_K = np.clip(new_K, 2.0, 40.0)
                self.K_right = 0.5 * new_K + 0.5 * self.K_right

    def reset_internal_state(self):
        self.vel_left = 0.0
        self.vel_right = 0.0


# =============================================================================
#  BODY AWARENESS — prediction error tracking + anomaly detection
# =============================================================================

class BodyAwareness:
    """Monitors the gap between the forward model's predictions and reality.
    This IS the robot's self-awareness."""

    def __init__(self, forward_model, history_len=500):
        self.model = forward_model
        self.history_len = history_len

        # Error tracking
        self.error_heading = deque(maxlen=history_len)
        self.error_velocity = deque(maxlen=history_len)
        self.error_combined = deque(maxlen=history_len)

        # Smoothed error (what the robot "feels")
        self.smooth_error = 0.0
        self.smooth_heading_err = 0.0
        self.smooth_vel_err = 0.0
        self.alpha = 0.05  # smoothing factor

        # Anomaly state
        self.anomaly_detected = False
        self.anomaly_type = "none"
        self.anomaly_confidence = 0.0
        self.baseline_error = 0.05  # learned "normal" error level
        self.adapting = False

        # Parameter history for visualization
        self.K_left_history = deque(maxlen=history_len)
        self.K_right_history = deque(maxlen=history_len)
        self.tau_history = deque(maxlen=history_len)

    def step(self, cmd_left, cmd_right, sensor_reading, dt):
        """One cycle of: predict → compare → detect → adapt → anchor."""

        # 1. PREDICT — what the robot thinks will happen (pure, no state mutation)
        prediction = self.model.predict(cmd_left, cmd_right, dt)

        # 2. MEASURE — what actually happened
        measured_omega = sensor_reading["gyro"][2]           # yaw rate
        euler = sensor_reading["euler"]
        yaw = euler[2]
        vx = sensor_reading["linear_vel"][0]
        vy = sensor_reading["linear_vel"][1]
        measured_vel_signed = vx * math.cos(yaw) + vy * math.sin(yaw)

        # 3. COMPARE — prediction error
        err_heading = abs(prediction["omega"] - measured_omega)
        err_velocity = abs(prediction["forward_vel"] - measured_vel_signed)
        err_combined = err_heading * 0.5 + err_velocity * 0.5

        self.error_heading.append(err_heading)
        self.error_velocity.append(err_velocity)
        self.error_combined.append(err_combined)

        # Smooth
        self.smooth_error = self.alpha * err_combined + (1 - self.alpha) * self.smooth_error
        self.smooth_heading_err = self.alpha * err_heading + (1 - self.alpha) * self.smooth_heading_err
        self.smooth_vel_err = self.alpha * err_velocity + (1 - self.alpha) * self.smooth_vel_err

        # 4. DETECT — is something wrong with my body?
        self._detect_anomaly()

        # 5. ADAPT — batch least-squares refit of body parameters
        self.model.record_and_refit(cmd_left, cmd_right, sensor_reading)

        # 6. ANCHOR — set model state to reality for next prediction
        self.model.anchor_state(measured_vel_signed, measured_omega)

        # Log parameter history
        self.K_left_history.append(self.model.K_left)
        self.K_right_history.append(self.model.K_right)
        self.tau_history.append(self.model.tau)

        return {
            "prediction": prediction,
            "measured_omega": measured_omega,
            "measured_vel": measured_vel_signed,
            "error_heading": err_heading,
            "error_velocity": err_velocity,
            "error_combined": err_combined,
            "smooth_error": self.smooth_error,
            "anomaly": self.anomaly_detected,
            "anomaly_type": self.anomaly_type,
        }

    def _detect_anomaly(self):
        """Diagnose what changed about the body from the error pattern."""
        threshold = self.baseline_error * 3.0 + 0.05

        if self.smooth_error > threshold:
            self.anomaly_detected = True
            self.adapting = True

            # Diagnose based on error pattern
            if self.smooth_heading_err > self.smooth_vel_err * 2:
                self.anomaly_type = "ASYMMETRY (motor imbalance or wheel issue)"
            elif self.smooth_vel_err > self.smooth_heading_err * 2:
                self.anomaly_type = "DRAG CHANGE (mass or friction changed)"
            else:
                self.anomaly_type = "BODY CHANGE (general parameter shift)"

            self.anomaly_confidence = min(1.0, self.smooth_error / threshold)
        else:
            self.anomaly_detected = False
            self.anomaly_type = "none"
            self.anomaly_confidence = 0.0


# =============================================================================
#  SIMULATION WORLD
# =============================================================================

class BeetleBotSim:
    """PyBullet simulation of BeetleBot with self-modeling brain."""

    def __init__(self, gui=True):
        self.dt = 1.0 / 240.0
        self.gui = gui

        # Connect
        mode = p.GUI if gui else p.DIRECT
        self.physics_client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.dt)

        # Ground plane
        self.plane_id = p.loadURDF("plane.urdf")
        p.changeDynamics(self.plane_id, -1, lateralFriction=0.8, restitution=0.1)

        # Load BeetleBot
        import os
        urdf_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "beetlebot.urdf")
        self.robot_id = p.loadURDF(
            urdf_path,
            basePosition=[0, 0, 0.05],
            baseOrientation=p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=False,
        )

        # Identify joints
        self.joint_map = {}
        for i in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, i)
            name = info[1].decode("utf-8")
            self.joint_map[name] = i

        self.left_wheel = self.joint_map["left_wheel_joint"]
        self.right_wheel = self.joint_map["right_wheel_joint"]
        self.flipper = self.joint_map["flipper_joint"]

        # Set wheel friction
        for wheel in [self.left_wheel, self.right_wheel]:
            p.changeDynamics(self.robot_id, wheel, lateralFriction=1.0)

        # Sensors
        self.sensors = SimulatedSensors(self.robot_id, (self.left_wheel, self.right_wheel))

        # Brain
        self.forward_model = ForwardModel()
        self.body_awareness = BodyAwareness(self.forward_model)

        # Motor commands
        self.cmd_left = 0.0
        self.cmd_right = 0.0
        self.cmd_flipper = 0.0

        # True motor gains (what physics actually uses — the robot doesn't know these)
        self.true_K_left = 15.0
        self.true_K_right = 15.0

        # State
        self.step_count = 0
        self.paused = False

        # Camera
        if gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=0.6,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=[0, 0, 0]
            )

    def apply_motors(self):
        """Apply motor commands to the physics sim."""
        torque_left = self.true_K_left * self.cmd_left
        torque_right = self.true_K_right * self.cmd_right

        p.setJointMotorControl2(self.robot_id, self.left_wheel,
                                controlMode=p.VELOCITY_CONTROL,
                                targetVelocity=torque_left,
                                force=5.0)
        p.setJointMotorControl2(self.robot_id, self.right_wheel,
                                controlMode=p.VELOCITY_CONTROL,
                                targetVelocity=torque_right,
                                force=5.0)

        # Flipper servo (position control)
        p.setJointMotorControl2(self.robot_id, self.flipper,
                                controlMode=p.POSITION_CONTROL,
                                targetPosition=self.cmd_flipper,
                                force=2.0,
                                maxVelocity=3.0)

    def step_simulation(self):
        """One physics + brain step."""
        if self.paused:
            return None

        self.apply_motors()
        p.stepSimulation()
        self.step_count += 1

        # Run brain at ~60Hz (every 4 physics steps at 240Hz)
        awareness_result = None
        if self.step_count % 4 == 0:
            sensor_data = self.sensors.read()
            awareness_result = self.body_awareness.step(
                self.cmd_left, self.cmd_right, sensor_data, self.dt * 4
            )

            # Update camera to follow robot
            if self.gui and self.step_count % 48 == 0:
                pos, _ = p.getBasePositionAndOrientation(self.robot_id)
                p.resetDebugVisualizerCamera(
                    cameraDistance=0.6, cameraYaw=45, cameraPitch=-30,
                    cameraTargetPosition=pos,
                )

        return awareness_result

    # --- SCENARIOS: things that change the robot's body ---

    def scenario_add_mass(self, extra_kg=0.5):
        """Strap weight to the robot. Forward model doesn't know about this."""
        print(f"\n>>> SCENARIO: Adding {extra_kg}kg mass to chassis")
        p.changeDynamics(self.robot_id, -1, mass=0.8 + extra_kg)

    def scenario_degrade_motor(self, side="left", factor=0.5):
        """Motor degradation — one motor loses power."""
        print(f"\n>>> SCENARIO: {side} motor degraded to {factor*100:.0f}% power")
        if side == "left":
            self.true_K_left = 15.0 * factor
        else:
            self.true_K_right = 15.0 * factor

    def scenario_change_friction(self, friction=0.2):
        """Change ground surface (ice, carpet, etc)."""
        print(f"\n>>> SCENARIO: Ground friction changed to {friction}")
        p.changeDynamics(self.plane_id, -1, lateralFriction=friction)

    def scenario_restore(self):
        """Reset everything to nominal."""
        print("\n>>> SCENARIO: Restoring all parameters to nominal")
        p.changeDynamics(self.robot_id, -1, mass=0.8)
        self.true_K_left = 15.0
        self.true_K_right = 15.0
        p.changeDynamics(self.plane_id, -1, lateralFriction=0.8)
        self.forward_model = ForwardModel()
        self.body_awareness = BodyAwareness(self.forward_model)


# =============================================================================
#  LIVE DASHBOARD — matplotlib visualization of self-model vs reality
# =============================================================================

def create_dashboard():
    """Creates a live-updating matplotlib dashboard."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    plt.ion()
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle("BeetleBot Self-Model Dashboard", fontsize=14, fontweight="bold")
    gs = GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

    ax_error = fig.add_subplot(gs[0, :])
    ax_error.set_title("Prediction Error (self-model vs reality)")
    ax_error.set_ylabel("Error")
    ax_error.set_ylim(0, 0.5)
    line_err, = ax_error.plot([], [], 'r-', linewidth=1.5, label="Combined error")
    line_err_h, = ax_error.plot([], [], 'b-', alpha=0.5, label="Heading error")
    line_err_v, = ax_error.plot([], [], 'g-', alpha=0.5, label="Velocity error")
    ax_error.legend(loc="upper right")
    ax_error.axhline(y=0.05, color='gray', linestyle='--', alpha=0.5, label="baseline")

    ax_kl = fig.add_subplot(gs[1, 0])
    ax_kl.set_title("K_left (motor gain estimate)")
    ax_kl.set_ylabel("K_left")
    ax_kl.set_ylim(0, 30)
    line_kl, = ax_kl.plot([], [], 'm-', linewidth=1.5)
    ax_kl.axhline(y=15.0, color='gray', linestyle='--', alpha=0.5, label="true nominal")
    ax_kl.legend(loc="upper right", fontsize=8)

    ax_kr = fig.add_subplot(gs[1, 1])
    ax_kr.set_title("K_right (motor gain estimate)")
    ax_kr.set_ylabel("K_right")
    ax_kr.set_ylim(0, 30)
    line_kr, = ax_kr.plot([], [], 'c-', linewidth=1.5)
    ax_kr.axhline(y=15.0, color='gray', linestyle='--', alpha=0.5, label="true nominal")
    ax_kr.legend(loc="upper right", fontsize=8)

    ax_status = fig.add_subplot(gs[2, 0])
    ax_status.set_title("Body Status")
    ax_status.axis("off")
    status_text = ax_status.text(0.05, 0.5, "Initializing...",
                                  transform=ax_status.transAxes,
                                  fontsize=12, verticalalignment='center',
                                  fontfamily='monospace',
                                  bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    ax_tau = fig.add_subplot(gs[2, 1])
    ax_tau.set_title("Tau (motor time constant estimate)")
    ax_tau.set_ylabel("Tau (s)")
    ax_tau.set_ylim(0, 0.5)
    line_tau, = ax_tau.plot([], [], 'orange', linewidth=1.5)
    ax_tau.axhline(y=0.15, color='gray', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.01)

    return {
        "fig": fig,
        "line_err": line_err, "line_err_h": line_err_h, "line_err_v": line_err_v,
        "line_kl": line_kl, "line_kr": line_kr, "line_tau": line_tau,
        "status_text": status_text,
        "ax_error": ax_error, "ax_kl": ax_kl, "ax_kr": ax_kr, "ax_tau": ax_tau,
    }


def update_dashboard(dash, awareness):
    """Update the dashboard with current body awareness state."""
    import matplotlib.pyplot as plt

    n = len(awareness.error_combined)
    if n < 2:
        return

    x = list(range(n))

    dash["line_err"].set_data(x, list(awareness.error_combined))
    dash["line_err_h"].set_data(x, list(awareness.error_heading))
    dash["line_err_v"].set_data(x, list(awareness.error_velocity))

    dash["line_kl"].set_data(x, list(awareness.K_left_history))
    dash["line_kr"].set_data(x, list(awareness.K_right_history))
    dash["line_tau"].set_data(x, list(awareness.tau_history))

    # Autoscale x
    for key in ["ax_error", "ax_kl", "ax_kr", "ax_tau"]:
        dash[key].set_xlim(0, max(n, 10))

    # Autoscale y for error
    max_err = max(max(awareness.error_combined, default=0.1), 0.1)
    dash["ax_error"].set_ylim(0, min(max_err * 1.5, 2.0))

    # Status
    if awareness.anomaly_detected:
        color = "lightsalmon"
        status = (
            f"ANOMALY DETECTED\n"
            f"Type: {awareness.anomaly_type}\n"
            f"Confidence: {awareness.anomaly_confidence:.0%}\n"
            f"Status: ADAPTING..."
        )
    elif awareness.adapting:
        color = "lightyellow"
        status = (
            f"ADAPTING\n"
            f"Re-learning body params...\n"
            f"K_L={awareness.model.K_left:.1f}  K_R={awareness.model.K_right:.1f}\n"
            f"Tau={awareness.model.tau:.3f}"
        )
    else:
        color = "lightgreen"
        status = (
            f"BODY OK\n"
            f"Self-model matches reality\n"
            f"K_L={awareness.model.K_left:.1f}  K_R={awareness.model.K_right:.1f}\n"
            f"Tau={awareness.model.tau:.3f}"
        )

    dash["status_text"].set_text(status)
    dash["status_text"].get_bbox_patch().set_facecolor(color)

    dash["fig"].canvas.draw_idle()
    dash["fig"].canvas.flush_events()


# =============================================================================
#  MAIN LOOP — drive around, break things, watch the robot figure it out
# =============================================================================

def main():
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    sim = BeetleBotSim(gui=True)
    dash = create_dashboard()

    print("=" * 60)
    print("  BeetleBot Self-Modeling Simulation")
    print("=" * 60)
    print("  WASD  = drive    Q/E = flipper    SPACE = pause")
    print("  1 = add mass     2 = degrade left motor")
    print("  3 = ice floor    4 = restore all")
    print("=" * 60)

    # Keyboard state
    keys_pressed = set()

    # Auto-drive pattern for hands-free demo
    auto_drive = True
    auto_t = 0.0
    scenario_schedule = [
        (5.0,  "mass"),
        (15.0, "restore"),
        (20.0, "motor"),
        (30.0, "restore"),
        (35.0, "friction"),
        (45.0, "restore"),
    ]
    schedule_idx = 0

    try:
        while True:
            # Check keyboard (PyBullet key events)
            key_events = p.getKeyboardEvents()
            for k, state in key_events.items():
                if state & p.KEY_IS_DOWN:
                    keys_pressed.add(k)
                if state & p.KEY_WAS_RELEASED:
                    keys_pressed.discard(k)

                # One-shot key actions
                if state & p.KEY_WAS_TRIGGERED:
                    if k == ord(' '):
                        sim.paused = not sim.paused
                        print("PAUSED" if sim.paused else "RESUMED")
                    elif k == ord('1'):
                        sim.scenario_add_mass(0.5)
                        auto_drive = False
                    elif k == ord('2'):
                        sim.scenario_degrade_motor("left", 0.5)
                        auto_drive = False
                    elif k == ord('3'):
                        sim.scenario_change_friction(0.15)
                        auto_drive = False
                    elif k == ord('4'):
                        sim.scenario_restore()
                        auto_drive = False

            # Motor commands from keyboard
            cmd_l = 0.0
            cmd_r = 0.0

            if not auto_drive:
                if ord('w') in keys_pressed:
                    cmd_l += 0.8
                    cmd_r += 0.8
                if ord('s') in keys_pressed:
                    cmd_l -= 0.8
                    cmd_r -= 0.8
                if ord('a') in keys_pressed:
                    cmd_l -= 0.4
                    cmd_r += 0.4
                if ord('d') in keys_pressed:
                    cmd_l += 0.4
                    cmd_r -= 0.4
                if ord('q') in keys_pressed:
                    sim.cmd_flipper = min(sim.cmd_flipper + 0.05, 2.0)
                if ord('e') in keys_pressed:
                    sim.cmd_flipper = max(sim.cmd_flipper - 0.05, -0.1)
            else:
                # Auto-drive: figure-8 pattern to exercise the self-model
                auto_t += sim.dt
                phase = auto_t % 8.0
                if phase < 2.0:
                    cmd_l, cmd_r = 0.7, 0.7       # straight
                elif phase < 4.0:
                    cmd_l, cmd_r = 0.3, 0.7        # turn right
                elif phase < 6.0:
                    cmd_l, cmd_r = 0.7, 0.7        # straight
                else:
                    cmd_l, cmd_r = 0.7, 0.3         # turn left

                # Trigger scheduled scenarios
                if schedule_idx < len(scenario_schedule):
                    trigger_time, scenario_name = scenario_schedule[schedule_idx]
                    if auto_t >= trigger_time:
                        if scenario_name == "mass":
                            sim.scenario_add_mass(0.5)
                        elif scenario_name == "motor":
                            sim.scenario_degrade_motor("left", 0.5)
                        elif scenario_name == "friction":
                            sim.scenario_change_friction(0.15)
                        elif scenario_name == "restore":
                            # Restore physics but keep the learned model
                            print("\n>>> RESTORING physics (keeping learned model)")
                            p.changeDynamics(sim.robot_id, -1, mass=0.8)
                            sim.true_K_left = 15.0
                            sim.true_K_right = 15.0
                            p.changeDynamics(sim.plane_id, -1, lateralFriction=0.8)
                        schedule_idx += 1

            sim.cmd_left = cmd_l
            sim.cmd_right = cmd_r

            # Step physics + brain
            result = sim.step_simulation()

            # Update dashboard at ~15Hz
            if result is not None and sim.step_count % 16 == 0:
                update_dashboard(dash, sim.body_awareness)

                if result["anomaly"]:
                    print(f"  [!] {sim.body_awareness.anomaly_type} "
                          f"(err={result['smooth_error']:.3f})")

            time.sleep(max(0, sim.dt - 0.001))

    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        p.disconnect()
        import matplotlib.pyplot as plt
        plt.close("all")


if __name__ == "__main__":
    main()
