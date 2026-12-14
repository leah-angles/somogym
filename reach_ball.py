"""Reach out and grab a ball at a position you give it, using only IMU feedback.

One-time setup (no window, takes a few minutes):
    python reach_ball.py --calibrate

Then, for any ball position (y z in sim units, arm base at the origin, z up):
    python reach_ball.py --target 0.5 6.0 --render

Add --thermal to drive the arm through the thermal actuator model instead of the
torque ramp: python reach_ball.py --target 0.5 6.0 --render --thermal

Other modes (all can be combined with --thermal):
  --target3d X Y Z       ball in 3D; the base rotation (limit 110.9 deg) aims the bend plane
  --sweep N              N random balls, prints how many were grasped, how fast, how much heat
  --compare-wave         same ball: constant currents versus the wave (needs the thermal model)
  --wave                 drive the muscles with the wave (--wave-T, --wave-eps, --wave-shift)
  --drag [K]             water drag on every link (K is a placeholder scale)
  --ringdown             how long the arm rings after a sudden torque jump (tune --drag with it)
  --imu-bias RAD         constant error on every IMU, redrawn each run
  --imu-drift RAD        IMU drift (random walk, rad per sqrt(s))
  --target-error DY DZ   the ball is really this far from where the controller thinks it is
  --target-noise STD     noise on the ball position the controller sees

Control loop (the flowchart):
  1. transform the target into the arm base frame
  2. feedforward: pick the (base, tip) command whose calibrated tip position is
     closest to the target; the actuator torque then ramps toward it
  3. read the tip position from the IMUs (never the true tip)
  4. when the IMU-estimated distance drops below the threshold, the grasp reflex
     latches (hold the base, curl the tip), then stop
  5. otherwise, once the torques have arrived, trim the command with the IMU error

What calibration does (the sim version of your one-time camera calibration):
  * sweeps a grid of (base, tip) commands and lets the arm settle at each one
  * fits a small correction so the IMU tip estimate matches the true tip
    -> environments/OctopusArm/tip_map.npz
  * fits a model of command -> tip position for the feedforward step
    -> environments/OctopusArm/reach_data.npz
After calibration the controller uses only the target and the IMU readings.

STATUS: written but not yet run against PyBullet. Everything was tested on a toy
planar arm only. Numbers marked PLACEHOLDER in actuator_model.py and the config
are guesses until fitted to measurements.
"""
import argparse
import os

import gym
import numpy as np
import yaml

import environments.OctopusArm  # registers OctopusArm-v0
from environments.OctopusArm.OctopusArm import imu_features
from environments.OctopusArm.actuator_model import wave_current

HERE = os.path.join("environments", "OctopusArm")
CONFIG_PATH = os.path.join(HERE, "benchmark_run_config.yaml")
TIP_MAP_PATH = os.path.join(HERE, "tip_map.npz")
REACH_PATH = os.path.join(HERE, "reach_data.npz")

# Observation layout (16 values): see OctopusArm.get_observation
TORQUES = slice(2, 4)    # applied torque of the base and tip portions
DIST = slice(12, 14)     # target - estimated tip (y, z)
EST_TIP = slice(14, 16)  # estimated tip (y, z)

DEG = 6  # polynomial degree of the command -> tip model


# ----------------------------------------------------------------- numeric parts
def mono(b, t, deg=DEG):
    """Monomials b^i t^j with i + j <= deg (b, t scaled to about [0,1] and [-1,1])."""
    return np.stack([b**i * t**j for i in range(deg + 1) for j in range(deg + 1 - i)], axis=-1)


def fit_ridge(X, Y, lam=1e-6, loo=True):
    """Ridge least squares, plus leave-one-out residuals when loo=True."""
    G = X.T @ X + lam * np.eye(X.shape[1])
    W = np.linalg.solve(G, X.T @ Y)
    if not loo:
        return W, None
    H = X @ np.linalg.solve(G, X.T)
    return W, (Y - X @ W) / (1.0 - np.diag(H))[:, None]


def kinematic_tip(angles, imu_idx, n_links, link_length):
    """Same kinematic estimate as OctopusArm.estimate_tip_position, without the offset."""
    known_idx = np.concatenate(([-1], imu_idx))
    known_ang = np.concatenate(([0.0], angles))
    la = np.interp(np.arange(n_links), known_idx, known_ang)
    return (link_length * np.stack([np.sin(la), np.cos(la)], axis=1)).sum(axis=0)


def predicted_tip(Wg, b_max, t_max, u):
    return mono(np.array(u[0] / b_max), np.array(u[1] / t_max)) @ Wg


def jacobian(Wg, b_max, t_max, u, h=1e-3):
    J = np.zeros((2, 2))
    for k in range(2):
        d = np.zeros(2)
        d[k] = h
        J[:, k] = (predicted_tip(Wg, b_max, t_max, u + d) - predicted_tip(Wg, b_max, t_max, u - d)) / (2 * h)
    return J


def best_command(Wg, b_max, t_max, target, Un=None, radius=0.2):
    """Command whose calibrated tip position is closest to the target.

    Un holds the settled calibration poses (commands scaled to [0,1] x [-1,1]).
    When given, only commands within `radius` of one of them are considered, so
    the model is never asked about poses it did not measure well.
    """
    B = np.linspace(0, 1, 61)
    T = np.linspace(-1, 1, 121)
    BB, TT = np.meshgrid(B, T, indexing="ij")
    pred = mono(BB, TT) @ Wg  # (61, 121, 2)
    d = np.linalg.norm(pred - np.asarray(target), axis=-1)
    if Un is not None and len(Un):
        P = np.stack([BB.ravel(), TT.ravel()], axis=1)
        near = np.min(np.linalg.norm(P[:, None, :] - Un[None, :, :], axis=2), axis=1)
        d = np.where(near.reshape(d.shape) <= radius, d, np.inf)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return np.array([B[i] * b_max, T[j] * t_max]), float(d[i, j])


def to_base_frame(p_global, R_base=None, d_base=None):
    """P_local = R_base^-1 (P_global - d_base).

    In the simulation the arm base is the origin and is not rotated, so this is
    the identity. On the real arm R_base and d_base would come from the base
    IMU / the mount measurement.
    """
    R_base = np.eye(2) if R_base is None else R_base
    d_base = np.zeros(2) if d_base is None else d_base
    return np.linalg.inv(R_base) @ (np.asarray(p_global, dtype=float) - d_base)


# ------------------------------------------------------------------- environment
def load_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def make_env(cfg, render):
    env = gym.make("OctopusArm-v0", run_config=cfg, render=render)
    return env, env.unwrapped  # unwrapped: no 100-step time limit


def drive(u, cmd):
    """What to pass to u.step: the (base, tip) torque command, or the three
    currents [I_BR, I_TR, I_TL] when the thermal actuator model is on."""
    return u.thermal.currents_for_command(cmd) if u.thermal is not None else cmd


def ramp_to(u, prev, cmd):
    """Move the torque from `prev` to `cmd` in small steps, at most 0.2 torque
    units per step (the simulator's own ramp rate). A sudden big jump makes the
    sim arm ring for seconds, because the sim has no water to damp it."""
    prev, cmd = np.asarray(prev, dtype=float), np.asarray(cmd, dtype=float)
    n = max(10, int(np.ceil(250.0 * np.max(np.abs(cmd - prev)))))
    for k in range(1, n + 1):
        c = prev + (cmd - prev) * k / n
        u.applied_torque = u._expand_command(c) * u.torque_multiplier
        u.step(c)


def ball_in_sim(u):
    """Where PyBullet really has the ball, (y, z), or None if it cannot be read."""
    try:
        import pybullet as p
        pos, _ = p.getBasePositionAndOrientation(u.target_id, physicsClientId=u.physics_client)
        return np.array(pos[1:])
    except Exception:
        return None


def ensure_ball(u, ball, verbose=True):
    """Make sure the ball in the simulator is where we asked; move it if not.
    Returns the position it was found at when it had to be moved, else None."""
    found = ball_in_sim(u)
    if found is None or np.linalg.norm(found - np.asarray(ball)) <= 0.05:
        return None
    import pybullet as p
    pos, orn = p.getBasePositionAndOrientation(u.target_id, physicsClientId=u.physics_client)
    p.resetBasePositionAndOrientation(u.target_id, [pos[0], float(ball[0]), float(ball[1])], orn,
                                      physicsClientId=u.physics_client)
    if verbose:
        print(f"WARNING: the ball in the simulator was at (y, z) = {found.round(2)}, not at "
              f"{np.asarray(ball).round(2)}; moved it there.")
    return found


def true_tip(u):
    return np.array(u.manipulators[0].get_backbone_positions())[-1][1:]


# ------------------------------------------------------------------- calibration
def calibrate(b_max, t_max, nb, nt):
    cfg = load_config()
    cfg["use_tip_map"] = False       # measure the plain kinematic estimate
    cfg["grasp_threshold"] = -1.0    # never trigger the grasp while calibrating
    cfg.pop("target_start_func", None)
    env, u = make_env(cfg, render=False)
    u.reset()

    U, A, T, J = [], [], [], []
    last = np.zeros(2)
    for ib, b in enumerate(np.linspace(0, b_max, nb)):
        tips = np.linspace(-t_max, t_max, nt)
        if ib % 2:
            tips = tips[::-1]  # snake order: no big tip jump between rows
        for t in tips:
            cmd = np.array([b, t])
            ramp_to(u, last, cmd)
            last = cmd
            prev, still = None, 0
            for _ in range(400):
                u.step(cmd)
                a, _ = u.get_imu_readings(noisy=False)
                if prev is not None and np.max(np.abs(a - prev)) < 1e-4:
                    still += 1
                else:
                    still = 0
                prev = a
                if still >= 5:
                    break
            # average the next 30 steps; a pose that still jitters is dropped below
            a_hist, t_hist = [], []
            for _ in range(30):
                u.step(cmd)
                a_hist.append(u.get_imu_readings(noisy=False)[0])
                t_hist.append(true_tip(u))
            clean = np.mean(a_hist, axis=0)
            jitter = float(np.max(np.std(t_hist, axis=0)))
            U.append(cmd)
            A.append(clean)
            T.append(np.mean(t_hist, axis=0))
            J.append(jitter)
        print(f"  swept base command {b:.3f}")
    offset = u.est_offset.copy()
    link_length, idx = u.link_length, np.array(u.imu_link_indices)
    n_links = len(u.manipulators[0].flexible_joint_indices)
    sigma = float(cfg.get("imu_angle_noise_std", 0.01))
    env.close()

    U, A, T, J = map(np.array, (U, A, T, J))
    ok = J < 0.05  # tip still moving by more than 0.05 when "settled" -> not trustworthy
    if (~ok).any():
        print(f"\nDropped {int((~ok).sum())} of {len(ok)} poses that kept jittering (base, tip commands):")
        print("  " + ", ".join(f"({b:.2f},{t:+.2f})" for b, t in U[~ok]))
    U, A, T = U[ok], A[ok], T[ok]

    def kin(a):
        return kinematic_tip(a, idx, n_links, link_length)

    K = np.array([kin(a) for a in A])
    rng = np.random.default_rng(0)
    M = 30  # noisy copies of each pose

    def noisy(Aset, Tset):
        An = np.repeat(Aset, M, axis=0) + rng.normal(0.0, sigma, (len(Aset) * M, Aset.shape[1]))
        return An, np.array([kin(a) for a in An]), np.repeat(Tset, M, axis=0)

    def feats(Aset):
        return np.array([imu_features(a) for a in Aset])

    # 1) learned correction for the IMU tip estimate, tested WITH sensor noise.
    # Held-out poses (5 folds). Fitting on noisy copies stops the fit from
    # amplifying sensor noise, which a fit on clean angles can do badly.
    folds = rng.permutation(len(A)) % 5
    e_kin, e_clean, e_noisy = [], [], []
    for f in range(5):
        tr, te = folds != f, folds == f
        W_clean, _ = fit_ridge(feats(A[tr]), T[tr] - K[tr], loo=False)
        An, Kn, Tn = noisy(A[tr], T[tr])
        W_noisy, _ = fit_ridge(feats(An), Tn - Kn, loo=False)
        An2, Kn2, Tn2 = noisy(A[te], T[te])
        F2 = feats(An2)
        e_kin.append(np.linalg.norm(Tn2 - (Kn2 + offset), axis=1))
        e_clean.append(np.linalg.norm(Tn2 - (Kn2 + F2 @ W_clean), axis=1))
        e_noisy.append(np.linalg.norm(Tn2 - (Kn2 + F2 @ W_noisy), axis=1))

    def stat(e):
        e = np.concatenate(e)
        return f"median {np.median(e):.2f}  95% {np.percentile(e, 95):.2f}  max {e.max():.2f}"

    print(f"\nIMU tip-estimate error WITH sensor noise ({sigma} rad per sensor), held-out poses (arm is about 7 long):")
    print(f"  kinematic only       : {stat(e_kin)}")
    print(f"  map fit on clean data: {stat(e_clean)}")
    print(f"  map fit with noise   : {stat(e_noisy)}   <- saved")

    An, Kn, Tn = noisy(A, T)
    W, _ = fit_ridge(feats(An), Tn - Kn, loo=False)
    pred = (Kn + feats(An) @ W).reshape(len(A), M, 2)
    sd = np.linalg.norm(pred.std(axis=1), axis=1)
    print(f"  noise in the saved estimate (1 sigma per reading): median {np.median(sd):.2f}  max {sd.max():.2f}")
    np.savez(TIP_MAP_PATH, W=W, imu_link_indices=idx, link_length=link_length)

    # 2) command -> tip model for the feedforward step
    Xg = mono(U[:, 0] / b_max, U[:, 1] / t_max)
    Wg, loo_g = fit_ridge(Xg, T)
    eg = np.linalg.norm(loo_g, axis=1)
    print(f"\ncommand -> tip model error: median {np.median(eg):.2f}  max {eg.max():.2f}")
    lo, hi = T.min(axis=0), T.max(axis=0)
    print(f"reachable with these commands: y {lo[0]:.1f} to {hi[0]:.1f}, z {lo[1]:.1f} to {hi[1]:.1f}")
    Un = np.column_stack([U[:, 0] / b_max, U[:, 1] / t_max])
    np.savez(REACH_PATH, Wg=Wg, b_max=b_max, t_max=t_max, lo=lo, hi=hi, tips=T, Un=Un)
    print(f"\nsaved {TIP_MAP_PATH} and {REACH_PATH}")


# ------------------------------------------------------------------- noise check
def noise_check():
    """Hold a few poses and compare the live tip estimate with the true tip."""
    if not os.path.exists(TIP_MAP_PATH):
        raise SystemExit("No calibration found. Run first:  python reach_ball.py --calibrate")
    cfg = load_config()
    cfg["grasp_threshold"] = -1.0
    cfg.pop("target_start_func", None)
    env, u = make_env(cfg, render=False)
    u.reset()
    print(f"IMU filter time constant: {u.imu_filter_tau} s; angle noise {u.imu_angle_noise_std} rad")
    last = np.zeros(2)
    for cmd in ([0.0, 0.0], [0.3, 0.3], [0.1, -0.5], [0.4, 0.0]):
        cmd = np.array(cmd)
        ramp_to(u, last, cmd)
        last = cmd
        for _ in range(300):
            u.step(cmd)
        est, tru = [], []
        for _ in range(200):
            obs, *_ = u.step(cmd)
            est.append(obs[EST_TIP])
            tru.append(true_tip(u))
        est, tru = np.array(est), np.array(tru)
        print(f"command {cmd}: true tip wobble {np.linalg.norm(tru.std(axis=0)):.3f}, "
              f"estimate noise {np.linalg.norm(est.std(axis=0)):.3f}, "
              f"average estimate error {np.linalg.norm(est.mean(axis=0) - tru.mean(axis=0)):.3f}")
    env.close()


# --------------------------------------------------------------------------- 3D target
def rotate_to_plane(p3, phi):
    """A global point (x, y, z) in the arm's bend plane: rotate by -phi about the vertical axis."""
    x, y, z = p3
    c, s = np.cos(phi), np.sin(phi)
    return np.array([x * c + y * s, -x * s + y * c, z])


def plan_azimuth(p3, phi_max_deg, reach):
    """Base rotation phi that puts a 3D target into the arm's bend plane.

    The arm bends in one plane, and the oblique portion rotates that plane.
    There are two rotations that work (the arm can bend to either side of the
    plane's axis); keep the ones inside the rotation limit and take the one the
    calibrated model can reach best. Returns (phi, planar (y, z)) or None.
    ASSUMPTION: the rotation is about the vertical axis through the base, and it
    is treated as instant and ideal (its own dynamics are not modelled).
    """
    x, y, z = p3
    phi0 = np.arctan2(-x, y)
    cands = [phi0, phi0 + np.pi if phi0 <= 0 else phi0 - np.pi]
    options = []
    for phi in cands:
        if abs(np.degrees(phi)) > phi_max_deg:
            continue
        loc = rotate_to_plane(p3, phi)
        _, d = best_command(reach["Wg"], reach["b_max"], reach["t_max"], loc[1:], reach["Un"])
        options.append((d, phi, loc[1:]))
    if not options:
        return None
    d, phi, planar = min(options, key=lambda o: o[0])
    return phi, planar


# --------------------------------------------------------------------------- run
def load_reach():
    if not (os.path.exists(TIP_MAP_PATH) and os.path.exists(REACH_PATH)):
        raise SystemExit("No calibration found. Run first:  python reach_ball.py --calibrate")
    d = np.load(REACH_PATH)
    return dict(Wg=d["Wg"], b_max=float(d["b_max"]), t_max=float(d["t_max"]),
                lo=d["lo"], hi=d["hi"], Un=d["Un"] if "Un" in d.files else None,
                tips=d["tips"] if "tips" in d.files else None)


def build_config(a):
    """Run config from the YAML plus the command-line options."""
    cfg = load_config()
    cfg.pop("target_start_func", None)
    if a.threshold is not None:
        cfg["grasp_threshold"] = a.threshold
    if a.thermal:
        cfg["actuator_model"] = "thermal"
        # the curl after the trigger acts over seconds (heating lag), not 0.2 s
        cfg["grasp_hold_steps"] = max(cfg.get("grasp_hold_steps", 20), 1500)
        if not cfg.get("imu_filter_tau"):
            cfg["imu_filter_tau"] = 0.3  # the arm moves over seconds, so smooth the IMU noise
    if a.grasp_max_speed is not None:
        cfg["grasp_max_speed"] = a.grasp_max_speed
    if a.drag is not None:
        cfg["water_drag"], cfg["drag_k"] = True, a.drag
    if a.imu_bias is not None:
        cfg["imu_bias_std"] = a.imu_bias
    if a.imu_drift is not None:
        cfg["imu_drift_std"] = a.imu_drift
    if a.target_noise is not None:
        cfg["target_obs_noise_std"] = a.target_noise
    return cfg


def wave_drive(u, u_cmd, t, w):
    """Currents from the flowchart's wave instead of a constant current.

    Channel i=1 is the base muscle (BR), i=2 the tip muscle on the side the
    command asks for (TR or TL); N=2. Each channel's amplitude is the steady
    current that command needs. Which channel gets which i is still an open
    design question; this is one reasonable choice.
    """
    amp = u.thermal.currents_for_command(u_cmd)
    tip = 1 if amp[1] >= amp[2] else 2
    out = np.zeros(3)
    if amp[0] > 0:
        out[0] = wave_current(1, 2, t, amp[0], w["T"], w["eps"], w["shift"])
    if amp[tip] > 0:
        out[tip] = wave_current(2, 2, t, amp[tip], w["T"], w["eps"], w["shift"])
    return out


def run_episode(u, reach, target, believed, steps, wave=None, verbose=True):
    """One reach-and-grasp. `target` is where the ball really is; `believed` is
    what the controller is told (they differ when a camera error is simulated)."""
    Wg, b_max, t_max, Un = reach["Wg"], reach["b_max"], reach["t_max"], reach["Un"]
    target, believed = np.asarray(target, float), np.asarray(believed, float)
    u_ff, d_best = best_command(Wg, b_max, t_max, believed, Un)
    u.target_start_pos = [0.5, float(target[0]), float(target[1])]
    u.target_believed = [float(believed[0]), float(believed[1])]
    obs = u.reset()
    ensure_ball(u, target, verbose)
    assert len(obs) == 16, f"expected 16 observation values, got {len(obs)}"
    thermal = u.thermal is not None
    if verbose:
        print(f"ball at (y, z) = {target.round(2)}; the controller is told {believed.round(2)}")
        print(f"feedforward command (base, tip) = {u_ff.round(3)}; model says it lands {d_best:.2f} from the target")
        if d_best > u.grasp_threshold:
            print("WARNING: the target looks outside the reachable range, so the arm will probably stop short.")
        if thermal:
            print(f"thermal actuator model ON ({'wave' if wave else 'constant current'}): feedforward currents "
                  f"[BR, TR, TL] = {u.thermal.currents_for_command(u_ff).round(3)} A "
                  f"(guideline: 0.15-0.17 A for 30 s or less)")
    lo_cmd, hi_cmd = np.array([0.0, -t_max]), np.array([b_max, t_max])
    u_cmd = u_ff.copy()
    info, grasp_step, trig_true, trig_pred, peak_I = {}, None, None, None, 0.0

    for step in range(steps):
        if thermal and wave is not None:
            action = wave_drive(u, u_cmd, step * u.action_time, wave)
        else:
            action = drive(u, u_cmd.copy())
        if thermal:
            peak_I = max(peak_I, float(np.max(action)))
        obs, reward, done, info = u.step(action)
        if info["grasped"] and grasp_step is None:
            grasp_step = step
            trig_true = true_tip(u)
            trig_pred = predicted_tip(Wg, b_max, t_max, u_cmd)
            if verbose:
                print(f"step {step} ({step * u.action_time:.1f} s): grasp triggered (IMU-estimated distance "
                      f"{info['grasp_est_dist']:.2f}, true distance {info['grasp_true_dist_at_trigger']:.2f})")
        if done:
            break
        # trim with IMU feedback, only once the actuators have caught up with the command
        if not info["grasped"] and step % 10 == 0:
            if thermal:
                arrived = u.thermal.settled()
            else:
                arrived = np.all(np.abs(obs[TORQUES] - u.group_torque_scale() * u_cmd) < 1.0)
            if arrived:
                J = jacobian(Wg, b_max, t_max, u_cmd)
                du = J.T @ np.linalg.solve(J @ J.T + 0.05 * np.eye(2), obs[DIST])
                u_cmd = np.clip(u_cmd + 0.3 * du, lo_cmd, hi_cmd)
        if verbose and step % (200 if thermal else 50) == 0:
            print(f"step {step}: estimated distance to ball {np.linalg.norm(obs[DIST]):.2f}, command {u_cmd.round(3)}")

    res = dict(target=target, believed=believed, d_model=d_best, u_ff=u_ff, grasped=grasp_step is not None,
               step=grasp_step, peak_I=peak_I, u_cmd=u_cmd, info=info, trig_true=trig_true,
               trig_pred=trig_pred, final_est=float(np.linalg.norm(obs[DIST])),
               final_true=float(np.linalg.norm(true_tip(u) - target)))
    res["t_s"] = None if grasp_step is None else grasp_step * u.action_time
    res["success"] = bool(res["grasped"] and info["grasp_true_dist_at_trigger"] <= u.grasp_success_radius)
    cap = u.run_config.get("grasp_capture_radius", 0.7)
    res["captured"] = bool(res["grasped"] and info["grasp_min_body_dist"] <= cap)  # at any moment
    res["held_end"] = bool(res["grasped"] and info["grasp_body_dist_now"] is not None
                           and info["grasp_body_dist_now"] <= cap)  # still around the ball at the end
    res["est_err"] = info.get("grasp_est_tip_error")
    res["est_speed"] = info.get("grasp_est_speed")
    if thermal and "actuator" in info:
        st = info["actuator"]
        res["heat"] = float(sum(st["i2t_A2s"]))
        res["violated"] = bool(any(st["over_time_limit"]) or any(x > 0 for x in st["over_current_s"]))
    return res


def print_result(u, res, a):
    cfg_r, info = u.run_config, res["info"]
    print("\n--- result ---")
    if res["trig_true"] is not None:  # compare at the trigger, before the curl moves the tip
        true_at, pred, when = res["trig_true"], res["trig_pred"], "at the trigger"
    else:
        true_at, pred, when = true_tip(u), predicted_tip(a_reach["Wg"], a_reach["b_max"], a_reach["t_max"], res["u_cmd"]), "at the end"
    at_limit = abs(res["u_cmd"][0]) >= a_reach["b_max"] - 1e-6 or abs(res["u_cmd"][1]) >= a_reach["t_max"] - 1e-6
    print(f"final command {res['u_cmd'].round(3)}{' (at the edge of the calibrated range)' if at_limit else ''}; "
          f"{when}: model predicted tip {pred.round(2)}, true tip {true_at.round(2)}")
    if not res["grasped"]:
        print(f"No grasp triggered. Final IMU-estimated distance {res['final_est']:.2f}, true distance {res['final_true']:.2f}.")
    else:
        print(f"Grasp at step {res['step']} ({res['t_s']:.1f} s). True distance at trigger "
              f"{info['grasp_true_dist_at_trigger']:.2f} ({'inside' if res['success'] else 'OUTSIDE'} the "
              f"{cfg_r['grasp_success_radius']} success radius).")
        print(f"At the trigger the estimated tip was {res['est_err']:.2f} from the true tip, moving at "
              f"{res['est_speed']:.2f} units/s (estimated).")
        print(f"Closest true tip approach while curling: {info['grasp_min_dist']:.2f}.")
        cap = cfg_r.get("grasp_capture_radius", 0.7)
        print(f"Closest approach of the arm BODY to the ball: {info['grasp_min_body_dist']:.2f} "
              f"({'captured' if res['captured'] else 'not captured'} at some moment, capture radius {cap}); "
              f"at the end of the hold the body was {info['grasp_body_dist_now']:.2f} from it "
              f"({'still around the ball' if res['held_end'] else 'NOT around the ball'}).")
    if u.thermal is not None and "actuator" in info:
        st = info["actuator"]
        print(f"actuators [BR, TR, TL]: temperature rise {st['T_K']} K, contraction {st['activation']}, "
              f"heat delivered {st['i2t_A2s']} A^2*s, peak current {res['peak_I']:.3f} A")
        if res.get("violated"):
            print("WARNING: the current guideline (0.15-0.17 A for 30 s or less) was broken: "
                  f"seconds over 0.17 A {st['over_current_s']}, longest stretch at/above 0.15 A "
                  f"{st['max_seconds_at_or_above_I_hold']} s")


def resolve_target(a, reach):
    """Planar (y, z) target from --target, or from --target3d through the base rotation."""
    if a.target3d:
        plan = plan_azimuth(a.target3d, a.phi_max, reach)
        if plan is None:
            raise SystemExit(f"The ball at {a.target3d} needs a base rotation beyond +-{a.phi_max} degrees.")
        phi, planar = plan
        print(f"base rotation phi = {np.degrees(phi):.1f} deg (limit {a.phi_max}); the ball is then at "
              f"(y, z) = {planar.round(2)} in the bend plane")
        return planar
    return to_base_frame(a.target)  # step 1 of the flowchart


def wave_params(a):
    return dict(T=a.wave_T, eps=a.wave_eps, shift=a.wave_shift)


def default_steps(a):
    return a.steps if a.steps is not None else (4000 if a.thermal else 600)


def run(a):
    global a_reach
    a_reach = reach = load_reach()
    believed = resolve_target(a, reach)
    err = np.array(a.target_error) if a.target_error else np.zeros(2)
    cfg = build_config(a)
    cfg["target_start_pos"] = [0.0, float(believed[0] + err[0]), float(believed[1] + err[1])]
    print(f"reachable range: y {reach['lo'][0]:.1f} to {reach['hi'][0]:.1f}, z {reach['lo'][1]:.1f} to {reach['hi'][1]:.1f}")
    env, u = make_env(cfg, a.render)
    wave = wave_params(a) if (a.wave and a.thermal) else None
    res = run_episode(u, reach, believed + err, believed, default_steps(a), wave)
    print_result(u, res, a)
    if a.render:
        input("Press Enter to close the window...")
    env.close()


def compare_wave(a):
    """Same ball, same arm: constant currents versus the wave."""
    global a_reach
    a.thermal = True
    a_reach = reach = load_reach()
    believed = resolve_target(a, reach)
    cfg = build_config(a)
    cfg["target_start_pos"] = [0.0, float(believed[0]), float(believed[1])]
    env, u = make_env(cfg, False)
    rows = []
    for label, wave in (("constant current", None), ("wave", wave_params(a))):
        print(f"\n===== {label} =====")
        res = run_episode(u, reach, believed, believed, default_steps(a), wave)
        rows.append((label, res))
    env.close()
    print("\nSame ball, same arm, thermal model on (wave parameters: "
          f"T={a.wave_T} s, eps={a.wave_eps}, shift={a.wave_shift}):")
    print(f"{'':18s} {'grasp at':>9s} {'true dist':>10s} {'body dist':>10s} {'heat A^2s':>10s} {'peak A':>7s} guideline")
    for label, r in rows:
        if r["grasped"]:
            i = r["info"]
            print(f"{label:18s} {r['t_s']:8.1f}s {i['grasp_true_dist_at_trigger']:10.2f} {i['grasp_min_body_dist']:10.2f} "
                  f"{r['heat']:10.3f} {r['peak_I']:7.3f} {'BROKEN' if r['violated'] else 'ok'}")
        else:
            print(f"{label:18s} {'none':>9s} {'-':>10s} {'-':>10s} {r['heat']:10.3f} {r['peak_I']:7.3f} {'BROKEN' if r['violated'] else 'ok'}")
    print("Without water drag in the model the wave can only delay the tip; a speed-up needs --drag.")


def sweep(a):
    """Many random balls through the whole pipeline; prints a success table."""
    global a_reach
    a_reach = reach = load_reach()
    cfg = build_config(a)
    env, u = make_env(cfg, False)
    rng = np.random.default_rng(a.seed)
    err = np.array(a.target_error) if a.target_error else np.zeros(2)
    wave = wave_params(a) if (a.wave and a.thermal) else None
    steps = a.steps if a.steps is not None else (2500 if a.thermal else 600)
    rows = []
    near_band = reach["tips"] is not None and not a.sweep_box
    print(f"{a.sweep} random balls " + ("near the calibrated reachable tips (+-0.3 jitter)" if near_band else
          f"anywhere in y {reach['lo'][0]:.1f}..{reach['hi'][0]:.1f}, z {reach['lo'][1]:.1f}..{reach['hi'][1]:.1f}"))
    for k in range(a.sweep):
        if near_band:
            believed = reach["tips"][rng.integers(len(reach["tips"]))] + rng.normal(0.0, 0.3, 2)
        else:
            believed = rng.uniform(reach["lo"], reach["hi"])
        res = run_episode(u, reach, believed + err, believed, steps, wave, verbose=False)
        rows.append(res)
        status = ("grasp at %.1f s, true dist %.2f (estimate off by %.2f, speed %.2f), %s at the end" % (
                      res["t_s"], res["info"]["grasp_true_dist_at_trigger"], res["est_err"], res["est_speed"],
                      "around the ball" if res["held_end"] else "NOT around the ball")
                  if res["grasped"] else "no grasp (final true dist %.2f)" % res["final_true"])
        print(f"  {k + 1:3d}. ball ({believed[0]:5.2f}, {believed[1]:5.2f}) model miss {res['d_model']:.2f}: {status}")
    env.close()

    ok_model = [r for r in rows if r["d_model"] <= 0.5]
    print(f"\nballs the calibrated model says are reachable (miss <= 0.5): {len(ok_model)} of {len(rows)}")
    for label, group in (("reachable by the model", ok_model), ("all balls", rows)):
        if not group:
            continue
        n = len(group)
        trig = sum(r["grasped"] for r in group)
        succ = sum(r["success"] for r in group)
        capt = sum(r["captured"] for r in group)
        held = sum(r["held_end"] for r in group)
        times = [r["t_s"] for r in group if r["grasped"]]
        line = (f"  {label}: triggered {trig}/{n}, true distance inside {u.grasp_success_radius} at trigger {succ}/{n}, "
                f"body near the ball at some moment {capt}/{n}, still around it at the end {held}/{n}")
        if times:
            line += f", median time to grasp {np.median(times):.1f} s"
        print(line)
        errs = [r["est_err"] for r in group if r["grasped"] and r["est_err"] is not None]
        if errs:
            print(f"    tip estimate error at the trigger: median {np.median(errs):.2f}, worst {np.max(errs):.2f}")
        if a.thermal:
            heats = [r["heat"] for r in group]
            viol = sum(r["violated"] for r in group)
            print(f"    median heat {np.median(heats):.3f} A^2*s, current guideline broken in {viol}/{n} runs")


def ringdown(a):
    """Jump the torque suddenly and see how long the tip takes to settle (tune --drag with this)."""
    cfg = build_config(a)
    env, u = make_env(cfg, False)
    u.reset()
    cmd = np.array([0.4, 0.4])
    u.applied_torque = u._expand_command(cmd) * u.torque_multiplier  # a sudden jump on purpose
    tips = []
    for _ in range(1000):
        u.step(cmd)
        tips.append(true_tip(u))
    tips = np.array(tips)
    final = tips[-100:].mean(axis=0)
    dev = np.linalg.norm(tips - final, axis=1)
    bad = np.where(dev > 0.05)[0]
    settle = (bad[-1] + 1) * u.action_time if len(bad) else 0.0
    print(f"water drag: {'ON, drag_k = ' + str(u.drag_k) if u.water_drag else 'off'}; joint damping: {cfg.get('joint_damping', 0.0)}")
    print(f"after a sudden torque jump the tip stays within 0.05 of its final position from {settle:.1f} s on "
          f"(window 10 s){'  <- still ringing' if settle > 9.5 else ''}; wobble in the last 2 s: "
          f"{np.linalg.norm(tips[-200:].std(axis=0)):.3f}")
    env.close()


a_reach = None

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Reach and grab a ball with only IMU feedback.")
    ap.add_argument("--calibrate", action="store_true", help="one-time calibration sweep (no window)")
    ap.add_argument("--noise-check", action="store_true", help="compare the live tip estimate with the true tip")
    ap.add_argument("--ringdown", action="store_true", help="how long the arm rings after a sudden torque jump")
    ap.add_argument("--target", nargs=2, type=float, metavar=("Y", "Z"), help="ball position in the bend plane")
    ap.add_argument("--target3d", nargs=3, type=float, metavar=("X", "Y", "Z"), help="ball position in 3D; the base rotation aims the bend plane")
    ap.add_argument("--phi-max", type=float, default=110.9, help="largest base rotation in degrees (110.9 from your arm notes)")
    ap.add_argument("--sweep", type=int, metavar="N", help="run N random balls and print success statistics")
    ap.add_argument("--sweep-box", action="store_true", help="with --sweep: balls anywhere in the bounding box, not near the reachable band")
    ap.add_argument("--compare-wave", action="store_true", help="same ball: constant currents versus the wave (thermal)")
    ap.add_argument("--steps", type=int, default=None, help="default 600, or 4000 with --thermal")
    ap.add_argument("--thermal", action="store_true", help="use the thermal actuator model (currents, heating lag)")
    ap.add_argument("--wave", action="store_true", help="with --thermal: drive the muscles with the wave")
    ap.add_argument("--wave-T", type=float, default=3.0, help="wave time scale in s (placeholder)")
    ap.add_argument("--wave-eps", type=float, default=1.0, help="wave speed epsilon (placeholder)")
    ap.add_argument("--wave-shift", type=float, default=0.0, help="wave phase shift (delta t)")
    ap.add_argument("--drag", type=float, nargs="?", const=0.01, default=None, metavar="K", help="turn on water drag (scale K, placeholder 0.01)")
    ap.add_argument("--imu-bias", type=float, default=None, metavar="RAD", help="constant IMU error per sensor (rad)")
    ap.add_argument("--imu-drift", type=float, default=None, metavar="RAD", help="IMU drift, rad per sqrt(s)")
    ap.add_argument("--target-error", nargs=2, type=float, metavar=("DY", "DZ"), help="the ball is really this far from where the controller thinks")
    ap.add_argument("--target-noise", type=float, default=None, metavar="STD", help="noise on the ball position the controller sees")
    ap.add_argument("--grasp-max-speed", type=float, default=None, metavar="V",
                    help="only trigger once the ESTIMATED tip moves slower than V units/s (try 0.2); off by default")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--threshold", type=float, default=None, help="grasp trigger on estimated distance")
    ap.add_argument("--b-max", type=float, default=0.6, help="largest base command in the sweep")
    ap.add_argument("--t-max", type=float, default=0.6, help="largest |tip| command in the sweep")
    ap.add_argument("--grid", nargs=2, type=int, default=[9, 13], metavar=("NB", "NT"))
    a = ap.parse_args()

    if a.calibrate:
        calibrate(a.b_max, a.t_max, a.grid[0], a.grid[1])
    elif a.noise_check:
        noise_check()
    elif a.ringdown:
        ringdown(a)
    elif a.compare_wave:
        compare_wave(a)
    elif a.sweep:
        sweep(a)
    elif a.target or a.target3d:
        run(a)
    else:
        ap.error("give --calibrate, --noise-check, --ringdown, --sweep N, --compare-wave, --target Y Z or --target3d X Y Z")
