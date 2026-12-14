import numpy as np
import os
from collections import deque
import pybullet as p
import yaml

from environments.OctopusArm.imu_model import MinIMU9Array
from environments.OctopusArm.imu_correction import ImuLearner

from somo.sm_manipulator_definition import SMManipulatorDefinition
from somo.sm_continuum_manipulator import SMContinuumManipulator

from environments import SomoEnv
from environments.OctopusArm.env_utils import (
    target_start_funcs,
    obstacle_start_funcs,
)


def imu_features(angles):
    """Constant, the angles, and all products of two angles (degree-2 features).

    Used by the learned tip map: tip = kinematic estimate + imu_features(angles) @ W.
    """
    a = np.asarray(angles, dtype=float).flatten()
    f = [1.0] + list(a)
    for i in range(len(a)):
        for j in range(i, len(a)):
            f.append(a[i] * a[j])
    return np.array(f)


class OctopusArm(SomoEnv.SomoEnv):

    def __init__(
        self,
        run_config=None,
        run_ID=None,
        render=False,
        debug=0,
        with_obstacle=False,
    ):

        # load the manipulator definition
        manipulator_def_file = os.path.join(
            os.path.dirname(__file__), "definitions/manipulator_definition.yaml"
        )
        manipulator_def = SMManipulatorDefinition.from_file(manipulator_def_file)
        manipulator_def.urdf_filename = os.path.join(
            os.path.dirname(__file__),
            "definitions/" + manipulator_def.manipulator_name + ".urdf",
        )

        # One action per actuator in the definition file. The tapered arm has one
        # actuator per link (14); the old definition had 2 (base and tip portion).
        # The policy/controller still gives only 2 numbers (base, tip). They are
        # copied onto the actuators of each portion in _expand_command().
        with open(manipulator_def_file) as f:
            n_act = len(yaml.safe_load(f)["actuator_definitions"])
        self.n_act = n_act
        self.n_base = min(run_config.get("base_portion_links", n_act // 2), n_act - 1)
        self.command_shape = (2,)

        active_actuators_list = [(list(range(n_act)), [0] * n_act)]
        manipulators = [SMContinuumManipulator(manipulator_def)]

        start_positions = [[0, 0, 0]]
        start_orientations = [p.getQuaternionFromEuler([0, 0, 0])]
        manipulator_base_constraints = ["static"]

        action_shape = (n_act,)

        # set some geometry params
        self.target_start_pos = [0.5] + run_config["target_start_pos"][1:]
        self.target_start_or = p.getQuaternionFromEuler(run_config["target_start_or"])

        # this is where a randomized sampling fn could be provided to change the target start at random
        self.get_target_start = None
        if "target_start_func" in run_config:
            self.get_target_start = target_start_funcs.target_start_funcs[
                run_config["target_start_func"]
            ]

        try:
            self.with_obstacle = with_obstacle or run_config["with_obstacle"]
        except:
            self.with_obstacle = with_obstacle

        self.get_obstacle_start = None
        if self.with_obstacle:
            self.obstacle_scale = run_config["obstacle_scale"]
            self.obstacle_pos = [0, 1.5, 6.0]
            self.obstacle_or = p.getQuaternionFromEuler([0, 0, 0])
            if "obstacle_start_func" in run_config:
                self.get_obstacle_start = obstacle_start_funcs.obstacle_start_funcs[
                    run_config["obstacle_start_func"]
                ]

        self.gravity_factor = run_config["gravity_factor"]

        # ---- IMU basics. !!! These lines were overwritten in the pasted file.
        # !!! The defaults below are my best reconstruction. Compare them with
        # !!! your original (git diff) and put your original values back.
        self.imu_link_indices = list(run_config.get("imu_link_indices", [0, 4, 9, 13]))
        self.link_length = run_config.get("link_length", 0.5)
        self.imu_angle_noise_std = run_config.get("imu_angle_noise_std", 0.01)  # legacy mode
        self.imu_gyro_noise_std = run_config.get("imu_gyro_noise_std", 0.02)  # legacy mode
        self.imu_filter_tau = run_config.get("imu_filter_tau", 0.0)  # legacy mode
        self.imu_rng = np.random.default_rng(run_config.get("seed"))
        self.est_offset = np.zeros(2)
        self._imu_filt = None
        self._last_est_tip = None

        # ---- MinIMU-9 (9-DOF) settings, overridable from the config
        # imu_mode:
        #   "tilt"      (default) what the real tracker does: each node's orientation
        #               from accel + calibrated magnetometer (drift-free), then the
        #               kinematic chain model gives the tip.
        #   "integrate" pure dead reckoning of the accelerometer (drifts badly;
        #               kept as an experiment)
        #   "legacy"    the old ideal-angle model with Gaussian noise
        self.imu_mode = run_config.get("imu_mode", "tilt")
        self.imu_mag_calibrated = run_config.get("imu_mag_calibrated", True)
        # Orientation filter in "tilt" mode:
        #   "static"  accel + mag every sample, no gyro (what the build guide describes).
        #             Reads the arm's own acceleration as tilt, so a ringing arm
        #             gives large errors.
        #   "mahony"  gyro-driven filter, slowly corrected by accel + mag (gains
        #             imu_kp_a / imu_kp_m). Rejects ringing and jitter.
        self.imu_fusion = run_config.get("imu_fusion", "static")
        # Gyro reading = average rate over each control step, from the rotation
        # between consecutive orientations (like a real gyro, which averages
        # internally). False = PyBullet's instantaneous angular velocity, which
        # aliases solver vibration into a random walk when integrated.
        self.imu_gyro_avg = run_config.get("imu_gyro_avg", True)
        self.imu_noise_scale = run_config.get("imu_noise_scale", 1.0)
        self.imu_cal_s = run_config.get("imu_cal_s", 1.0)
        self.imu_nav_kwargs = dict(
            kp_a=run_config.get("imu_kp_a", 0.1),
            kp_m=run_config.get("imu_kp_m", 0.05),
            ki=run_config.get("imu_ki", 0.0),
        )
        # MUST equal the gravity the sim uses (196.2 * gravity_factor below)
        self.imu_gravity = run_config.get("imu_gravity", 196.2 * self.gravity_factor)
        self.imu_tip_lever = run_config.get("imu_tip_lever", 0.5 * self.link_length)
        # Persistent board: the SAME physical sensors every run (offsets from this
        # seed, plus a small fresh part per power-up). None = new random board each
        # episode. Needed for run-to-run learning: errors can only be learned if
        # they repeat.
        self.imu_board_seed = run_config.get("imu_board_seed")
        self.imu_run_bias_frac = run_config.get("imu_run_bias_frac", 0.2)
        # Run-to-run learning of the IMU angle error (tilt mode only). Every run is
        # logged against ground truth; before each run the correction is refitted
        # from all past runs. Files go in imu_learn_dir (imu_runs.csv = the curve).
        self.learner = None
        self._imu_raw_angles = None
        self._imu_used_angles = None
        if run_config.get("imu_learn", False) and self.imu_mode == "tilt":
            self.learner = ImuLearner(
                run_config.get(
                    "imu_learn_dir",
                    os.path.join(os.path.dirname(__file__), "imu_learning"),
                ),
                len(self.imu_link_indices),
                mode=run_config.get("imu_learn_mode", "tip"),  # "tip" or "angle"
                harmonics=run_config.get("imu_learn_harmonics", 1),
                apply=run_config.get("imu_learn_apply", True),
            )
        self.imus = None  # built in reset(), action_time is not known yet
        self._imu_ready = False
        self._imu_fresh = False

        # ---- optional realism, ALL OFF BY DEFAULT ----------------------------
        # Water drag: strong across a link, weak along it. The 1.1085 / 0.0360
        # ratio is from your notes on the paper; drag_k (overall scale) is a
        # PLACEHOLDER to tune with `reach_ball.py --ringdown`.
        self.water_drag = bool(run_config.get("water_drag", False))
        self.drag_k = run_config.get("drag_k", 0.01)
        self.drag_cn = run_config.get("drag_cn", 1.1085)
        self.drag_ct = run_config.get("drag_ct", 0.0360)
        self._drag_link_mass = 0.00294
        # IMU errors on top of the white noise (legacy mode only):
        #   bias: constant error per sensor, redrawn every episode (rad)
        #   drift: random walk, models a gyro-integrated channel (rad per sqrt(s))
        self.imu_bias_std = run_config.get("imu_bias_std", 0.0)
        self.imu_drift_std = run_config.get("imu_drift_std", 0.0)
        self._imu_bias = np.zeros(len(self.imu_link_indices))
        self._imu_drift = np.zeros(len(self.imu_link_indices))
        # What the controller is told about the ball (camera error). The success
        # checks always use the true ball position.
        self.target_believed = run_config.get("target_believed")  # [y, z] or None
        self.target_obs_bias_std = run_config.get("target_obs_bias_std", 0.0)
        self.target_obs_noise_std = run_config.get("target_obs_noise_std", 0.0)
        self._target_bias = np.zeros(2)
        self._meas_cache = None

        # Learned tip map from `python reach_ball.py --calibrate` (optional).
        # It corrects the kinematic estimate using one-time calibration data.
        # Only used in legacy IMU mode.
        self.tip_map_W = None
        if run_config.get("use_tip_map", True):
            tip_map_path = os.path.join(os.path.dirname(__file__), "tip_map.npz")
            if os.path.exists(tip_map_path):
                m = np.load(tip_map_path)
                if list(m["imu_link_indices"]) == list(self.imu_link_indices) and abs(
                    float(m["link_length"]) - self.link_length
                ) < 1e-9:
                    self.tip_map_W = m["W"]
                else:
                    print(
                        "WARNING: tip_map.npz was made for different IMU links; "
                        "ignoring it. Re-run: python reach_ball.py --calibrate"
                    )

        # grasp settings (distances in sim units; the arm is ~7.9 long)
        self.grasp_threshold = run_config.get("grasp_threshold", 0.8)  # on ESTIMATED dist
        self.grasp_success_radius = run_config.get("grasp_success_radius", 1.0)  # on TRUE dist
        self.grasp_curl_action = run_config.get("grasp_curl_action", 1.0)
        self.grasp_hold_steps = run_config.get("grasp_hold_steps", 20)  # 0 = never end early
        self.grasp_confirm_steps = run_config.get("grasp_confirm_steps", 3)  # steps in a row below threshold
        # Optional: only trigger once the ESTIMATED tip has stopped moving (units/s, 0 = off).
        # Uses only IMU data. Speed is measured over grasp_speed_window steps.
        self.grasp_max_speed = run_config.get("grasp_max_speed", 0.0)
        self.grasp_speed_window = int(run_config.get("grasp_speed_window", 30))
        self.grasp_success_bonus = run_config.get("grasp_success_bonus", 300.0)
        self.false_grasp_penalty = run_config.get("false_grasp_penalty", 50.0)
        self._reset_grasp_state()

        # Optional thermal actuator model (run config: actuator_model: thermal).
        # Then step() takes 3 currents in amps [I_BR, I_TR, I_TL] instead of the
        # 2-value (base, tip) torque command. See actuator_model.py.
        self.thermal = None
        if run_config.get("actuator_model") == "thermal":
            from environments.OctopusArm.actuator_model import ThreeChannelActuator

            assert not run_config.get(
                "action_noise"
            ), "action_noise is not supported with the thermal actuator model"
            self.thermal = ThreeChannelActuator(**run_config.get("actuator_params", {}))
            self.grasp_current = run_config.get("grasp_current", self.thermal.params.I_limit)
            # the thermal model, not the fixed-rate ramp, now sets the torque dynamics
            run_config = dict(run_config)
            run_config["max_torque_rate"] = 1.0e6

        if "action_noise" in run_config:
            self.action_noise = run_config["action_noise"]
            if (
                self.action_noise
            ):  # only do the assertions below if action_noise is not None
                assert (
                    len(self.action_noise) == 2
                ), f"action_noise has to be a list of lists with means and stand deviations"
                assert len(self.action_noise[0]) == len(
                    self.action_noise[1]
                ), f"action_noise means and stds have to be the same dimension"
                assert (
                    len(self.action_noise[0]),
                ) == self.command_shape, (
                    f"action_noise means and stds have to match the 2-value (base, tip) command"
                )
        else:
            self.action_noise = None

        super().__init__(
            manipulators=manipulators,
            start_positions=start_positions,
            start_orientations=start_orientations,
            manipulator_base_constraints=manipulator_base_constraints,
            active_actuators_list=active_actuators_list,
            action_shape=action_shape,
            run_config=run_config,
            gravity=[
                0,
                0,
                196.2 * self.gravity_factor,
            ],  # scale factor 20 applied to gravity, then divided it by 4 to make the task easier
            ground_plane_height=None,
            run_ID=run_ID,
            render=render,
            debug=debug,
        )

    # ------------------------------------------------------------------ grasp
    def _reset_grasp_state(self):
        self.grasped = False
        self._steps_since_grasp = 0
        self._grasp_base_action = 0.0
        self._grasp_tip_action = 0.0
        self._grasp_est_dist = None
        self._grasp_true_dist = None
        self._grasp_min_dist = None
        self._grasp_min_body_dist = None
        self._near_count = 0
        self._grasp_currents = np.zeros(3)
        self._est_hist = deque(maxlen=self.grasp_speed_window + 1)
        self._grasp_est_err = None
        self._grasp_speed = None
        self._trigger_disabled = False

    def _expand_command(self, command):
        """(base, tip) command -> one value per actuator.

        The first n_base actuators get the base value, the rest the tip value.
        SomoEnv.step wants one value per actuator, so env.action_space is
        n_act-long, but OctopusArm.step takes only the 2-value command.
        """
        command = np.asarray(command, dtype=float).flatten()
        assert (
            command.shape == self.command_shape
        ), f"OctopusArm.step takes a (base, tip) command of shape {self.command_shape}, got {command.shape}"
        full = np.empty(self.n_act)
        full[: self.n_base] = command[0]
        full[self.n_base :] = command[1]
        return full

    def _drag_forces(self):
        """Water drag on every flexible link, as external forces for SomoEnv.step.

        F = -k * (Cn*|v_across|*v_across + Ct*|v_along|*v_along). The force is
        capped so it can never reverse a link's velocity within one step, which
        keeps this explicit force stable.
        """
        body = self.manipulators[0].bodyUniqueId
        links = list(self.manipulators[0].flexible_joint_indices)
        states = p.getLinkStates(
            body, links, computeLinkVelocity=1, physicsClientId=self.physics_client
        )
        forces = []
        for idx, ls in zip(links, states):
            pos = np.array(ls[0])
            v = np.array(ls[6])
            axis = np.array(p.getMatrixFromQuaternion(ls[5])).reshape(3, 3)[:, 2]
            v_along = np.dot(v, axis) * axis
            v_across = v - v_along
            f = -self.drag_k * (
                self.drag_cn * np.linalg.norm(v_across) * v_across
                + self.drag_ct * np.linalg.norm(v_along) * v_along
            )
            f_max = 0.8 * self._drag_link_mass * np.linalg.norm(v) / self.action_time
            f_norm = np.linalg.norm(f)
            if f_norm > f_max > 0.0:
                f = f * (f_max / f_norm)
            forces.append((body, idx, f.tolist(), pos.tolist(), p.WORLD_FRAME))
        return forces

    def _get_measured_target(self, true_yz):
        """The ball position the controller is told: believed position (or the
        true one) plus a per-episode bias and per-step noise. Cached per step."""
        if self._meas_cache is None:
            base = (
                np.array(self.target_believed, dtype=float)
                if self.target_believed is not None
                else np.array(true_yz, dtype=float)
            )
            self._meas_cache = (
                base
                + self._target_bias
                + self.imu_rng.normal(0.0, self.target_obs_noise_std, 2)
            )
        return self._meas_cache

    def group_torque_scale(self):
        """Torque per unit command for (base, tip). torque_multiplier may be a
        scalar or one value per actuator, so read the first actuator of each portion."""
        tm = np.broadcast_to(
            np.asarray(self.torque_multiplier, dtype=float), (self.n_act,)
        )
        return np.array([tm[0], tm[self.n_base]])

    def release_grasp(self):
        """End the grasp reflex (the flowchart's retract): the caller's currents
        apply again and the trigger stays off until the next reset."""
        self.grasped = False
        self._trigger_disabled = True
        self._near_count = 0

    def _grasp_action(self):
        """Reflex command once grasp has latched: hold base, curl tip."""
        return np.array([self._grasp_base_action, self._grasp_tip_action], dtype=float)

    def _filter_imu(self, angles):
        """First-order low-pass on the IMU angles, advanced once per observation.
        (legacy IMU mode only)"""
        if self.imu_filter_tau <= 0.0:
            return angles
        if self._imu_filt is None:
            self._imu_filt = np.array(angles, dtype=float)
        else:
            alpha = 1.0 - np.exp(-self.action_time / self.imu_filter_tau)
            self._imu_filt = self._imu_filt + alpha * (angles - self._imu_filt)
        return self._imu_filt.copy()

    def _estimated_tip_and_target(self):
        """The tip estimate the controller just saw (same filtered reading as the
        observation), plus the target (y, z)."""
        if self._last_est_tip is not None:
            est_tip = self._last_est_tip
        else:
            imu_angles, _ = self.get_imu_readings(noisy=True)
            est_tip = self.estimate_tip_position(imu_angles)
        target_pos, _ = p.getBasePositionAndOrientation(
            self.target_id, physicsClientId=self.physics_client
        )
        target_yz = self._get_measured_target(np.array(target_pos[1:]))
        return est_tip, target_yz, float(np.linalg.norm(target_yz - est_tip))

    def _true_body_target_dist(self):
        """PRIVILEGED (evaluation only): distance from the ball to the nearest
        point along the arm's backbone. An octopus arm wraps with its distal
        length, so this says how close the arm BODY got, not just the tip."""
        bb = np.array(self.manipulators[0].get_backbone_positions())[:, 1:]
        target_pos, _ = p.getBasePositionAndOrientation(
            self.target_id, physicsClientId=self.physics_client
        )
        return float(np.min(np.linalg.norm(bb - np.array(target_pos[1:]), axis=1)))

    def _true_tip_target_dist(self):
        """PRIVILEGED: ground truth, used only for reward / success / logging."""
        tip = np.array(self.manipulators[0].get_backbone_positions())[-1][1:]
        target_pos, _ = p.getBasePositionAndOrientation(
            self.target_id, physicsClientId=self.physics_client
        )
        return float(np.linalg.norm(tip - np.array(target_pos[1:])))

    def step(self, action):
        action = np.array(action, dtype=float).flatten()

        thermal = self.thermal is not None
        if thermal:
            # input: currents in amps [I_BR, I_TR, I_TL]. SomoEnv.reset() sends a
            # full-length start action; treat it as zero current.
            if action.shape == (self.n_act,):
                action = np.zeros(3)
            assert action.shape == (3,), (
                f"thermal mode takes 3 currents [I_BR, I_TR, I_TL] in amps, got shape {action.shape}"
            )
            currents = np.clip(action, 0.0, None)
            if self.grasped:
                currents = self._grasp_currents
            torques = self.thermal.step(currents, self.action_time)  # (base, tip)
            full_action = self._expand_command(
                np.clip(torques / self.group_torque_scale(), -1.0, 1.0)
            )
        else:
            full_action = None

        # SomoEnv.reset() calls step() with a start action as long as action_space
        # (one value per actuator). Reduce it to the (base, tip) command by taking
        # the first actuator of each portion; the start action is zeros anyway.
        if (not thermal) and action.shape == (self.n_act,) and self.n_act != self.command_shape[0]:
            action = np.array([action[0], action[self.n_base]])

        if (not thermal) and (
            self.action_noise
        ):  # todo: move this deeper into somoenv; make sure that action limit / action space is handled correctly
            means = self.action_noise[0]
            stds = self.action_noise[1]
            action += self.np_random.normal(means, stds)

            action = np.clip(
                action, self.action_space.low[0], self.action_space.high[0]
            )  # assert action limits are obeyed

        # once grasp has latched, the reflex overrides the commanded action
        if self.grasped and not thermal:
            action = self._grasp_action()
        if full_action is None:
            full_action = self._expand_command(action)

        if self.imu_drift_std > 0.0:
            self._imu_drift = self._imu_drift + self.imu_rng.normal(
                0.0, self.imu_drift_std * np.sqrt(self.action_time), self._imu_drift.shape
            )
        external = self._drag_forces() if self.water_drag else None

        # tell get_observation() that the physics is about to advance one control
        # step, so the IMU integrators must advance exactly once
        self._imu_fresh = True
        obs, reward, done, info = super().step(action=full_action, external_forces=external)
        self._imu_log_step()

        try:
            failure_penalty = self.run_config["failure_penalty"]
        except:
            failure_penalty = 0

        if done:
            reward -= failure_penalty

        # ---- grasp trigger: uses ONLY the IMU-based tip estimate and the target
        if (
            not self.grasped
            and not self._trigger_disabled
            and not done
            and not getattr(self, "stabilizing", False)
        ):
            est_tip, target_yz, est_dist = self._estimated_tip_and_target()
            # speed of the ESTIMATED tip over the last window (IMU data only)
            self._est_hist.append(np.array(est_tip, dtype=float))
            if len(self._est_hist) > self.grasp_speed_window:
                est_speed = float(
                    np.linalg.norm(self._est_hist[-1] - self._est_hist[0])
                    / (self.grasp_speed_window * self.action_time)
                )
            else:
                est_speed = float("inf")  # not enough history yet
            still_enough = self.grasp_max_speed <= 0.0 or est_speed <= self.grasp_max_speed
            # require several steps in a row so one noisy reading cannot fire it
            near = est_dist < self.grasp_threshold and still_enough
            self._near_count = self._near_count + 1 if near else 0
            if self._near_count >= self.grasp_confirm_steps:
                true_dist = self._true_tip_target_dist()
                true_tip_yz = np.array(self.manipulators[0].get_backbone_positions())[-1][1:]
                self._grasp_est_err = float(np.linalg.norm(np.array(est_tip) - true_tip_yz))
                self._grasp_speed = est_speed
                self._grasp_min_body_dist = self._true_body_target_dist()
                self.grasped = True
                self._steps_since_grasp = 0
                # Hold the base at the torque it has NOW, not at its command. The
                # torque ramps slowly toward the command, so holding the command
                # would keep pulling the arm away after the trigger.
                t_now = np.array(self.applied_torque).flatten()
                self._grasp_base_action = float(
                    np.clip(t_now[0] / self.group_torque_scale()[0], -1.0, 1.0)
                )
                self._grasp_min_dist = true_dist
                # Grasp = BOOST the tip current in the direction it is already
                # curling (the flowchart's "boost current"). Reversing the sign
                # would first unwind the curl and pull the tip away from the ball.
                tip_torque = t_now[self.n_base]
                if abs(tip_torque) > 1.0:
                    self._grasp_tip_action = float(np.sign(tip_torque)) * self.grasp_curl_action
                else:
                    # tip not curled yet: curl toward the ball's side
                    # (fixed-action tests: tip+ bends toward -y, tip- toward +y)
                    dy = target_yz[0] - est_tip[0]
                    self._grasp_tip_action = (
                        self.grasp_curl_action if dy < 0 else -self.grasp_curl_action
                    )
                if thermal:
                    dy_t = target_yz[0] - est_tip[0]
                    self._grasp_currents = self.thermal.grasp_currents(
                        self.grasp_current, prefer_positive=(dy_t < 0)
                    )
                self._grasp_est_dist = est_dist
                self._grasp_true_dist = true_dist
                if true_dist <= self.grasp_success_radius:
                    reward += self.grasp_success_bonus
                else:
                    reward -= self.false_grasp_penalty
        elif self.grasped:
            self._steps_since_grasp += 1
            self._grasp_min_dist = min(
                self._grasp_min_dist, self._true_tip_target_dist()
            )
            self._grasp_min_body_dist = min(
                self._grasp_min_body_dist, self._true_body_target_dist()
            )
            if (
                self.grasp_hold_steps > 0
                and self._steps_since_grasp >= self.grasp_hold_steps
            ):
                done = True

        info = dict(info) if isinstance(info, dict) else {}
        info["grasped"] = self.grasped
        info["grasp_est_dist"] = self._grasp_est_dist
        info["grasp_true_dist_at_trigger"] = self._grasp_true_dist
        info["grasp_min_dist"] = self._grasp_min_dist  # closest true TIP approach since trigger
        info["grasp_min_body_dist"] = self._grasp_min_body_dist  # closest true BODY approach since trigger
        info["grasp_est_tip_error"] = self._grasp_est_err  # |estimated tip - true tip| at the trigger
        info["grasp_est_speed"] = self._grasp_speed  # estimated tip speed at the trigger (units/s)
        info["grasp_body_dist_now"] = self._true_body_target_dist() if self.grasped else None
        if thermal:
            info["actuator"] = self.thermal.state()
        info["grasp_held"] = bool(
            self.grasped
            and self._true_tip_target_dist() <= self.grasp_success_radius
        )
        return (obs, reward, done, info)

    # ------------------------------------------------------------ observation
    def get_observation_shape(self):
        # possible observation flags: target_pos, target_or, torques
        obs_dimension_per_sample = {
            "target_pos": 2,
            "target_or": 1,
            "target_velocity": 2,
            "positions": 2,
            "velocities": 2,
            "tip_pos": 2,
            "tip_target_dist_vector": 2,
            "angles": 1,
            "curvatures": 1,
            "applied_input_torques": 2,
            "imu_angles": 1,
            "imu_gyro": 1,
            "est_tip_pos": 2,
            "est_tip_target_dist_vector": 2,
            "tip_orientation_error": 1,
        }

        obs_flags = self.run_config["observation_flags"]
        obs_len = 0
        for f in obs_flags:
            num_pts = obs_flags[f] if obs_flags[f] is not None else 1
            obs_len += num_pts * obs_dimension_per_sample[f]
        return (obs_len,)

    def get_observation(self):
        obs_flags = self.run_config["observation_flags"]

        self._meas_cache = None
        self.manipulator_states = self.get_manipulator_states(
            components=list(obs_flags.keys())
        )
        state = np.array([])

        # todo: add contact observations

        # TODO MAJOR: update observations. they were written for manipulator in xy plane, but now we are in a different plane
        # todo: related major todo: double check this in all envs
        if "target_pos" in obs_flags or "target_or" in obs_flags:
            target_pos, target_or_quat = p.getBasePositionAndOrientation(
                self.target_id,
                physicsClientId=self.physics_client,
            )
            if "target_pos" in obs_flags:
                state = np.concatenate(
                    (state, self._get_measured_target(np.array(target_pos)[1:]))
                )
            if "target_or" in obs_flags:
                target_or = p.getEulerFromQuaternion(target_or_quat)
                state = np.concatenate((state, np.array([target_or[0]])))

        if "target_velocity" in obs_flags:
            target_velocity = np.array(
                p.getBaseVelocity(
                    bodyUniqueId=self.target_id,
                    physicsClientId=self.physics_client,
                )[0]
            )
            state = np.concatenate((state, np.array(target_velocity)[1:]))

        if "positions" in obs_flags:
            positions = np.array(
                [state["positions"][:, 1:] for state in self.manipulator_states]
            )
            if obs_flags["positions"]:
                positions = np.array(
                    [
                        self.reduce_state_len(ps, obs_flags["positions"])
                        for ps in positions
                    ]
                )
            state = np.concatenate((state, positions.flatten()))

        if "velocities" in obs_flags:
            velocities = np.array(
                [state["velocities"][:, 1:] for state in self.manipulator_states]
            )
            if obs_flags["velocities"]:
                velocities = np.array(
                    [
                        self.reduce_state_len(vs, obs_flags["velocities"])
                        for vs in velocities
                    ]
                )
            state = np.concatenate((state, velocities.flatten()))

        if "tip_pos" in obs_flags or "tip_target_dist_vector" in obs_flags:
            positions = np.array(
                [state["positions"][:, 1:] for state in self.manipulator_states]
            )
            tip_pos = positions[0][-1]
            if "tip_target_dist_vector" in obs_flags:
                target_pos, _ = p.getBasePositionAndOrientation(self.target_id)
                state = np.concatenate((state, target_pos[1:] - tip_pos))
            if "tip_pos" in obs_flags:
                state = np.concatenate((state, tip_pos))

        if "angles" in obs_flags:
            # todo: this backbone angle stuff seems to have a problem... rethink how to read this - maybe get joint angles instead. try to get to angles that are 0 in one of the axes in case of planar manipulators
            angles = np.array([state["angles"] for state in self.manipulator_states])
            if obs_flags["angles"]:
                angles = np.array(
                    [
                        self.reduce_state_len(angs, obs_flags["angles"])
                        for angs in angles
                    ]
                )
            state = np.concatenate((state, angles.flatten()))

        if "curvatures" in obs_flags:
            curvatures = np.array(
                [state["curvatures"] for state in self.manipulator_states]
            )
            if obs_flags["curvatures"]:
                curvatures = np.array(
                    [
                        self.reduce_state_len(cs, obs_flags["curvatures"])
                        for cs in curvatures
                    ]
                )
            state = np.concatenate((state, curvatures.flatten()))

        if "applied_input_torques" in obs_flags:
            # one value per portion (base, tip); all actuators in a portion carry
            # the same torque, so the first actuator of each portion represents it
            t = np.array(self.applied_torque).flatten()
            applied_input_torques = np.array([t[0], t[self.n_base]])
            state = np.concatenate((state, applied_input_torques))

        if "tip_orientation_error" in obs_flags:
            assert self.target_x_orientation, (
                f"you are requesting to observe tip orientation error, but "
                f"self.target_x_orientation has not been initialized. double check the "
                f"target function you use to assign target position and orientation."
            )

            num_links = len(self.manipulators[0].flexible_joint_indices)
            last_link_state = p.getLinkState(
                self.manipulators[0].bodyUniqueId,
                num_links - 1,
                physicsClientId=self.physics_client,
            )
            tip_orientation_x = p.getEulerFromQuaternion(last_link_state[1])[0]
            orientation_error = self.target_x_orientation - tip_orientation_x

            # take care of angle wrapping
            if -np.pi < orientation_error < np.pi:
                orientation_error_wrapped = orientation_error
            elif np.pi < orientation_error:
                orientation_error_wrapped = -(2 * np.pi - orientation_error)
            else:
                orientation_error_wrapped = 2 * np.pi + orientation_error

            state = np.concatenate((state, np.array([orientation_error_wrapped])))

        # ---- IMU block.
        # Layout with the OctopusArm run config (16 values):
        #   [0:2] target (y, z)   [2:4] applied torques   [4:8] IMU angles
        #   [8:12] IMU gyro       [12:14] target - est tip   [14:16] est tip
        #
        # imu_mode "tilt": angles from the 9-DOF sensors, est tip from the kinematic
        # chain. "integrate": est tip dead-reckoned. "legacy": the old model.
        if (
            "imu_angles" in obs_flags
            or "imu_gyro" in obs_flags
            or "est_tip_pos" in obs_flags
            or "est_tip_target_dist_vector" in obs_flags
        ):
            est_tip = None
            if self.imu_mode in ("tilt", "integrate"):
                if self._imu_ready:
                    if self._imu_fresh:
                        self._imu_update()
                        self._imu_fresh = False
                    imu_angles = self.imus.tilt_angles()
                    imu_gyro = self.imus.gyro_x()
                    if self.imu_mode == "tilt":
                        self._imu_raw_angles = imu_angles
                        imu_angles = self._apply_learned_correction(imu_angles)
                        self._imu_used_angles = imu_angles
                    if self.imu_mode == "integrate":
                        est_tip = self.imus.tip_sim(self.imu_tip_lever)
                    else:  # tilt: angles -> kinematic chain, like the real tracker
                        imu_angles = self._filter_imu(imu_angles)
                        est_tip = None  # computed below by estimate_tip_position
                else:
                    # inside SomoEnv.reset(): sensors are not powered on yet
                    n_imu = len(self.imu_link_indices)
                    imu_angles = np.zeros(n_imu)
                    imu_gyro = np.zeros(n_imu)
                    est_tip = np.zeros(2)
            else:  # legacy
                imu_angles, imu_gyro = self.get_imu_readings(noisy=True)
                imu_angles = self._filter_imu(imu_angles)
            if "imu_angles" in obs_flags:
                state = np.concatenate((state, imu_angles))
            if "imu_gyro" in obs_flags:
                state = np.concatenate((state, imu_gyro))
            if "est_tip_pos" in obs_flags or "est_tip_target_dist_vector" in obs_flags:
                if est_tip is None:
                    est_tip = self.estimate_tip_position(imu_angles)
                self._last_est_tip = est_tip
                if "est_tip_target_dist_vector" in obs_flags:
                    target_pos, _ = p.getBasePositionAndOrientation(
                        self.target_id, physicsClientId=self.physics_client
                    )
                    state = np.concatenate(
                        (state, self._get_measured_target(np.array(target_pos[1:])) - est_tip)
                    )
                if "est_tip_pos" in obs_flags:
                    state = np.concatenate((state, est_tip))

        return state

    # -------------------------------------------------------------------- IMU
    def make_imus(self, seed):
        """(Re)build the MinIMU-9 sensor array. Needs self.action_time, so it can
        only be called after the constructor has finished."""
        self.imus = MinIMU9Array(
            len(self.imu_link_indices),
            self.action_time,
            seed,
            self.imu_gravity,
            noise_scale=self.imu_noise_scale,
            nav_kwargs=self.imu_nav_kwargs,
            cal_s=self.imu_cal_s,
            fusion="mahony" if self.imu_mode == "integrate" else self.imu_fusion,
            integrate=(self.imu_mode == "integrate"),
            mag_calibrated=self.imu_mag_calibrated,
            board_seed=self.imu_board_seed,
            run_bias_frac=self.imu_run_bias_frac,
            gyro_from_orientation=self.imu_gyro_avg,
        )

    def _imu_link_states(self):
        body = self.manipulators[0].bodyUniqueId
        st = p.getLinkStates(
            body,
            self.imu_link_indices,
            computeLinkVelocity=1,
            physicsClientId=self.physics_client,
        )
        R = [np.array(p.getMatrixFromQuaternion(s[5])).reshape(3, 3) for s in st]
        return st, R

    def _imu_power_on(self):
        """Arm at rest right after reset: this is the ONLY place truth is used
        (the start pose, i.e. the initial condition of the integrators)."""
        st, R = self._imu_link_states()
        self.imus.power_on(R, [s[0] for s in st], [s[6] for s in st])

    def _imu_update(self):
        st, R = self._imu_link_states()
        self.imus.step(R, [s[7] for s in st], [s[6] for s in st])

    def _apply_learned_correction(self, raw_angles):
        """Subtract the error predicted from past runs (no-op without a learner)."""
        if self.learner is None:
            return raw_angles
        return np.asarray(raw_angles) - self.learner.correction(raw_angles)

    def _imu_log_step(self):
        """Log raw reading vs ground truth for the learner (never used by control)."""
        if (
            self.learner is None
            or not self._imu_ready
            or self._imu_raw_angles is None
            or self._last_est_tip is None
            or getattr(self, "stabilizing", False)
        ):
            return
        true_angles, _ = self.get_imu_readings(noisy=False)
        true_tip = np.array(self.manipulators[0].get_backbone_positions())[-1][1:]
        self.learner.log(
            self._imu_raw_angles, self._imu_used_angles, true_angles,
            self._last_est_tip, true_tip, self._chain_tip(self._imu_raw_angles),
        )

    def _link_orientation_angle(self, link_state):
        """Planar angle of a link's long axis in the y-z plane (0 = straight up)."""
        rot = np.array(p.getMatrixFromQuaternion(link_state[5])).reshape(3, 3)
        axis = rot[:, 2]  # the link's local z axis expressed in world coordinates
        return float(np.arctan2(axis[1], axis[2]))

    def get_imu_readings(self, noisy=True):
        """Angle (rad) and angular rate (rad/s) at each IMU link (legacy model;
        also used with noisy=False for calibration / debugging)."""
        body = self.manipulators[0].bodyUniqueId
        angles, gyros = [], []
        for idx in self.imu_link_indices:
            ls = p.getLinkState(
                body,
                idx,
                computeLinkVelocity=1,
                physicsClientId=self.physics_client,
            )
            angles.append(self._link_orientation_angle(ls))
            gyros.append(ls[7][0])  # angular velocity about x, the planar axis
        angles = np.array(angles)
        gyros = np.array(gyros)
        if noisy:
            angles = angles + self.imu_rng.normal(
                0, self.imu_angle_noise_std, angles.shape
            )
            gyros = gyros + self.imu_rng.normal(
                0, self.imu_gyro_noise_std, gyros.shape
            )
            angles = angles + self._imu_bias + self._imu_drift
        # Unwrap along the chain (base reference = 0): neighbouring sensors differ
        # by less than 180 degrees, so the angle stays continuous when the arm
        # curls past +-pi instead of jumping by 2*pi.
        angles = np.unwrap(np.concatenate(([0.0], angles)))[1:]
        return angles, gyros

    def _chain_tip(self, imu_angles):
        """Tip (y, z) from the kinematic chain alone: no offset, no learned map.

        The base is fixed, so link -1 has angle 0. Link angles in between are
        interpolated linearly, then each link adds link_length along its direction.
        """
        n_links = len(self.manipulators[0].flexible_joint_indices)
        known_idx = np.concatenate(([-1], self.imu_link_indices))
        known_ang = np.concatenate(([0.0], imu_angles))
        link_angles = np.interp(np.arange(n_links), known_idx, known_ang)
        steps = self.link_length * np.stack(
            [np.sin(link_angles), np.cos(link_angles)], axis=1
        )
        return steps.sum(axis=0)

    def estimate_tip_position(self, imu_angles):
        """Estimate the tip (y, z) from IMU angles alone.

        With a trained run-to-run learner (imu_learn_mode "tip"): chain model +
        learned residual + the rest-pose offset. Otherwise the older behaviour:
        chain model + learned tip_map.npz, or chain model + rest-pose offset.
        """
        kin = self._chain_tip(imu_angles)
        if self.learner is not None and self.learner.tip_active:
            return kin + self.learner.tip_residual(imu_angles) + self.est_offset
        if self.tip_map_W is not None:
            return kin + imu_features(imu_angles) @ self.tip_map_W
        return kin + self.est_offset

    def calibrate_estimator(self):
        """One-time calibration at reset: absorbs the base offset and tip-link length.

        Uses the true tip once, at rest. This stands in for the one-time camera
        calibration on the real arm. After this, the estimate uses IMUs only.
        """
        self.est_offset = np.zeros(2)
        learned = self.learner is not None and self.learner.tip_active
        if self.tip_map_W is not None and not learned:
            return  # the learned map already includes the offset
        if self.imu_mode == "tilt" and self._imu_ready:
            # like the camera fit on the real arm: calibrate with what the
            # sensors actually read at the rest pose
            angles = self._apply_learned_correction(self.imus.tilt_angles())
        else:
            angles, _ = self.get_imu_readings(noisy=False)
        true_tip = np.array(self.manipulators[0].get_backbone_positions())[-1][1:]
        self.est_offset = true_tip - self.estimate_tip_position(angles)

    def reset(self, run_render=False):
        # SomoEnv.reset() steps the sim and calls get_observation(); the IMUs
        # are not powered on until it has finished
        if self.learner is not None:
            self.learner.end_run()  # save the previous run and refit the correction
        self._imu_ready = False
        self._imu_fresh = False
        super().reset(run_render=run_render)
        self._reset_grasp_state()
        if self.thermal is not None:
            self.thermal.reset()
        # Optional extra joint damping (run config: joint_damping, off by default).
        # The sim has no water, so a disturbed arm rings far longer than a real
        # underwater arm would. EXPERIMENTAL: start small (0.05); large values can
        # make the simulation unstable. Check the effect with --noise-check.
        damping = self.run_config.get("joint_damping", 0.0)
        if damping > 0.0:
            body = self.manipulators[0].bodyUniqueId
            for j in range(p.getNumJoints(body, physicsClientId=self.physics_client)):
                p.changeDynamics(
                    body, j, jointDamping=damping, physicsClientId=self.physics_client
                )
        self._imu_bias = self.imu_rng.normal(0.0, self.imu_bias_std, len(self.imu_link_indices))
        self._imu_drift = np.zeros(len(self.imu_link_indices))
        self._target_bias = self.imu_rng.normal(0.0, self.target_obs_bias_std, 2)
        if self.water_drag:
            body = self.manipulators[0].bodyUniqueId
            first = list(self.manipulators[0].flexible_joint_indices)[0]
            m = p.getDynamicsInfo(body, first, physicsClientId=self.physics_client)[0]
            if m > 0.0:
                self._drag_link_mass = m
        self._imu_filt = None
        self._last_est_tip = None
        # power on the MinIMU-9s: a new random board (offsets, noise) each episode
        if self.imu_mode in ("tilt", "integrate"):
            self.make_imus(int(self.imu_rng.integers(2**31 - 1)))
            self._imu_power_on()
            self._imu_ready = True
        if self.learner is not None:
            self.learner.begin_run()
        self.calibrate_estimator()
        return self.get_observation()

    def get_reward(self, *args, **kwargs):
        if self.stabilizing:
            return 0

        # possible reward flags: tip_target_dist_squared, tip_target_dist_abs, bonus_at_0.1, bonus_at_0.05
        reward_flags = self.run_config["reward_flags"]

        tip_pos = np.array(self.manipulators[0].get_backbone_positions())[-1][1:]
        target_pos, target_or_quat = p.getBasePositionAndOrientation(
            self.target_id,
            physicsClientId=self.physics_client,
        )
        dist = np.linalg.norm(tip_pos - target_pos[1:])

        reward = 0

        # Todo: throw error when reward_flag exists that isn't supported

        if "tip_target_dist_squared" in reward_flags:
            tip_target_dist_squared_reward = np.square(dist)
            self.reward_component_info[
                "tip_target_dist_squared"
            ] += tip_target_dist_squared_reward
            reward += (
                reward_flags["tip_target_dist_squared"] * tip_target_dist_squared_reward
            )

        if "tip_target_dist" in reward_flags:
            tip_target_dist_reward = dist
            self.reward_component_info["tip_target_dist"] += tip_target_dist_reward
            reward += reward_flags["tip_target_dist"] * tip_target_dist_reward

        if "bonus_at_2" in reward_flags and np.isclose(dist, 0.0, atol=2).all():
            self.reward_component_info["bonus_at_2"] += 1
            reward += reward_flags["bonus_at_2"]

        if "tip_orientation_reward" in reward_flags:
            assert self.target_x_orientation, (
                f"you are requesting to reward tip orientation error, but "
                f"self.target_x_orientation has not been initialized. double check the "
                f"target function you use to assign target position and orientation."
            )

            num_links = len(self.manipulators[0].flexible_joint_indices)
            last_link_state = p.getLinkState(
                self.manipulators[0].bodyUniqueId,
                num_links - 1,
                physicsClientId=self.physics_client,
            )
            tip_orientation_x = p.getEulerFromQuaternion(last_link_state[1])[0]
            orientation_error = self.target_x_orientation - tip_orientation_x

            # take care of angle wrapping
            if -np.pi < orientation_error < np.pi:
                orientation_error_wrapped = orientation_error
            elif np.pi < orientation_error:
                orientation_error_wrapped = -(2 * np.pi - orientation_error)
            else:
                orientation_error_wrapped = 2 * np.pi + orientation_error

            orientation_error_wrapped_abs = np.abs(orientation_error_wrapped)
            self.reward_component_info[
                "tip_orientation_reward"
            ] += orientation_error_wrapped_abs
            reward += (
                reward_flags["tip_orientation_reward"] * orientation_error_wrapped_abs
            )

        if "bonus_at_1" in reward_flags and np.isclose(dist, 0.0, atol=1).all():
            self.reward_component_info["bonus_at_1"] += 1
            reward += reward_flags["bonus_at_1"]

        if "bonus_at_0.5" in reward_flags and np.isclose(dist, 0.0, atol=0.5).all():
            self.reward_component_info["bonus_at_0.5"] += 1
            reward += reward_flags["bonus_at_0.5"]

        return reward

    def modify_physics(self):
        if self.get_obstacle_start is not None:
            self.obstacle_pos, self.obstacle_or = self.get_obstacle_start(self)

        if self.get_target_start is not None:
            (
                self.target_start_pos,
                self.target_start_or,
                self.target_x_orientation,
            ) = self.get_target_start(self)

        object_urdf_path = os.path.join(
            os.path.dirname(__file__), "definitions/additional_urdfs/target_sphere.urdf"
        )
        self.target_id = p.loadURDF(
            object_urdf_path,
            self.target_start_pos,
            self.target_start_or,
            useFixedBase=1,
            physicsClientId=self.physics_client,
        )

        if self.with_obstacle and self.obstacle_scale:
            obstacle_urdf_path = os.path.join(
                os.path.dirname(__file__), "definitions/additional_urdfs/obstacle.urdf"
            )
            self.obstacle_id = p.loadURDF(
                obstacle_urdf_path,
                self.obstacle_pos,
                self.obstacle_or,
                globalScaling=self.obstacle_scale,
                useFixedBase=1,
                physicsClientId=self.physics_client,
            )

    def get_cam_settings(self):
        opt_str = "--background_color_red=1.0 --background_color_green=1.0 --background_color_blue=1.0"
        # cam_width, cam_height = 1920, 1640
        cam_width, cam_height = (
            None,
            None,
        )
        if cam_width is not None and cam_height is not None:
            opt_str += " --width=%d --height=%d" % (cam_width, cam_height)

        cam_distance, cam_yaw, cam_pitch, cam_xyz_target = (
            8.0,
            90.0,
            0.0,
            [0.0, 0.0, 5],
        )

        return opt_str, cam_distance, cam_yaw, cam_pitch, cam_xyz_target

    def check_success(self):
        return self._true_tip_target_dist() <= self.grasp_success_radius
