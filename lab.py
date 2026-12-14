"""Parameter lab for the octopus-arm reach-and-grasp model.

Purpose: change a parameter (the current, the wave phase shift, the ball position,
a thermal constant, drag, sensor error ...) and see how the reaching and grasping
respond. It is NOT meant to make the arm succeed; it shows what each parameter does.

The control algorithm is your flowchart, run as written:
  1. the ball position is the target (in the arm's bend plane)
  2. each muscle channel i gets the wave
         I_i(t) = I_max * sqrt( 1 / (1 + exp( -(t/T - (i/N)*eps + shift) )) )
     (mode=constant instead gives every channel I_max from t=0)
  3. the tip position comes from the IMUs only (never the true tip)
  4. when the IMU-estimated tip is within `threshold` of the ball, the grasp
     reflex boosts the current on the curling tip muscle (the grasp), for hold_s
  5. then retract: the currents are cut and the muscles cool (optionally with an
     antagonist braking pulse), for retract_s
  6. otherwise `shift` can be adjusted over time (adapt_gain; 0 = off)

Run from the repo root (each command starts with python):
    lab.py --list                                   all parameters, defaults, meaning
    lab.py                                          one run with the defaults, saves lab_run.png
    lab.py --set ball_y=-1 --set ball_z=5.5 --set shift=0.5 --render
    lab.py --scan shift=-1,0,1,2                    one parameter over several values
    lab.py --scan shift=-1,0,1,2 --scan i_max=0.13,0.15,0.17 --metric min_tip_dist
Values of per-channel parameters use "/" (channels=BR/TR, i_max=0.12/0.17); a scan
uses "," between the values it tries.

NUMBERS marked PLACEHOLDER (time constants, full-contraction temperature,
hysteresis, drag scale, sensor errors, wave T) are guesses until fitted to
measurements. Which muscle gets which wave index i, and the rule for adjusting
the shift, are open design questions: here they are the `channels` order and the
adapt_gain rule, so you can try alternatives.
"""
import argparse
import csv
import difflib
import itertools
import os

import numpy as np

from reach_ball import ball_in_sim, best_command, ensure_ball, load_config, load_reach, make_env, true_tip
from environments.OctopusArm.actuator_model import MuscleParams, ThreeChannelActuator, wave_current

CH = {"BR": 0, "TR": 1, "TL": 2}
MUSCLE_KEYS = ("k_heat", "tau_heat", "tau_cool", "dT_full", "hyst_width", "tau_max", "I_limit", "I_hold", "t_limit")
DIST = slice(12, 14)     # target - estimated tip (observation)
EST_TIP = slice(14, 16)  # estimated tip (observation)
_M = MuscleParams()

PARAMS = {
    # ---- the ball
    "ball_y": (-2.0, "ball position y (sim units, arm base at the origin; positive torque bends toward -y)"),
    "ball_z": (6.0, "ball position z (up); the straight arm reaches about 7.9"),
    "ball_err_y": (0.0, "camera error: the ball is REALLY this far from where the controller thinks (y)"),
    "ball_err_z": (0.0, "camera error in z"),
    "target_noise": (0.0, "camera noise on the ball position the controller sees, per step (sim units)"),
    # ---- the wave (your flowchart)
    "channels": ("BR/TR/TL", "which muscles get the wave and in what order: the order sets i=1..N (names BR, TR, TL)"),
    "i_max": ("auto", "I_max in amps per channel, e.g. 0.12/0.17 (one value = all channels); auto = what the calibrated model suggests"),
    "mode": ("wave", "wave = the sigmoid wave; constant = every channel at I_max from t=0"),
    "T": (3.0, "wave time scale in s (PLACEHOLDER)"),
    "eps": (1.0, "wave speed epsilon: spreads the channels' start times"),
    "shift": (0.0, "phase shift (delta t): moves the whole wave earlier (+) or later (-)"),
    "adapt_gain": (0.0, "closed loop on the shift: shift += gain * (estimated distance - threshold) * interval; 0 = open loop"),
    "adapt_interval": (1.0, "seconds between shift adjustments"),
    "shift_min": (-5.0, "lowest allowed shift"),
    "shift_max": (5.0, "highest allowed shift"),
    # ---- grasp and retract
    "threshold": (0.5, "grasp when the IMU-estimated tip is this close to the ball (sim units)"),
    "confirm_steps": (3.0, "...for this many 10 ms steps in a row"),
    "max_speed": (0.0, "only grasp once the estimated tip moves slower than this (units/s); 0 = off"),
    "grasp_current": (0.17, "amps on the curling tip muscle during the grasp (the boost)"),
    "hold_s": (5.0, "seconds the grasp boost is held"),
    "retract_s": (30.0, "seconds simulated after the grasp is released (0 = skip the retract)"),
    "brake_current": (0.0, "amps on the OPPOSITE tip muscle at the start of the retract (antagonist braking)"),
    "brake_s": (0.0, "seconds of that braking pulse"),
    "duration_s": (30.0, "longest time to try to reach before giving up (s)"),
    # ---- the muscles (thermal model)
    "k_heat": (_M.k_heat, "K per A^2: steady temperature rise = k_heat * I^2 (anchored: guide's 3-6 K at 0.2 A)"),
    "tau_heat": (_M.tau_heat, "s, heating time constant (PLACEHOLDER)"),
    "tau_cool": (_M.tau_cool, "s, cooling time constant (PLACEHOLDER)"),
    "dT_full": (_M.dT_full, "K rise at which a muscle is fully contracted (PLACEHOLDER)"),
    "hyst_width": (_M.hyst_width, "heating-vs-cooling gap as a fraction of dT_full (PLACEHOLDER)"),
    "tau_max": (_M.tau_max, "sim torque units at full contraction"),
    "I_limit": (_M.I_limit, "A, guideline ceiling"),
    "I_hold": (_M.I_hold, "A, guideline: at or above this no longer than t_limit"),
    "t_limit": (_M.t_limit, "s, guideline duration"),
    # ---- water, sensors
    "drag_k": (0.0, "water drag scale; 0 = off (try 0.01; PLACEHOLDER)"),
    "drag_cn": (1.1085, "drag across a link (from your paper notes)"),
    "drag_ct": (0.0360, "drag along a link (from your paper notes)"),
    "imu_noise": (0.01, "IMU white noise, rad per sensor (PLACEHOLDER)"),
    "imu_bias": (0.0, "constant IMU error per sensor, rad (redrawn each run)"),
    "imu_drift": (0.0, "IMU drift, rad per sqrt(s)"),
    "imu_filter_tau": (0.3, "low-pass time constant on the IMU angles, s (0 = off)"),
    "seed": (0, "random seed for sensor noise"),
    "imu_mode":        ("minimu9", "minimu9 = 9-DOF + integration, legacy = old tilt-angle model"),
    "imu_noise_scale": (1.0, "0 = ideal 9-DOF sensors, 1 = MinIMU-9 datasheet noise/bias"),
    "imu_kp_a":        (0.1,  "AHRS accel (gravity) gain"),
    "imu_kp_m":        (0.05, "AHRS magnetometer gain"),
}

METRICS = {
    "min_tip_dist": "closest the TRUE tip got to the ball (whole run)",
    "t_min_tip": "time of that closest approach (s)",
    "min_body_dist": "closest any part of the arm got to the ball",
    "t_trigger": "time the grasp triggered (s; empty if it never did)",
    "true_at_trigger": "true tip-ball distance when the grasp triggered",
    "est_at_trigger": "IMU-estimated tip-ball distance when the grasp triggered",
    "held_end": "1 if the arm body was still within 0.7 of the ball at the end of the hold",
    "t_retract": "seconds after release for the tip to return within 0.5 of its rest position",
    "heat": "heat delivered, sum of I^2*t over the muscles (A^2*s)",
    "peak_I": "highest current applied (A)",
    "peak_T": "highest temperature rise in any muscle (K)",
    "violated": "1 if the 0.15-0.17 A / 30 s guideline was broken",
    "max_tip_speed": "fastest the true tip moved (units/s); the heating alone drives it slowly, so a high value means swinging",
    "max_est_error": "largest |IMU-estimated tip - true tip| during the run",
    "est_err_at_trigger": "|IMU-estimated tip - true tip| at the moment the grasp triggered",
}


# --------------------------------------------------------------------- parameters
def parse_value(name, text):
    default = PARAMS[name][0]
    return text.strip() if isinstance(default, str) else float(text)


def check_name(name):
    if name not in PARAMS:
        close = difflib.get_close_matches(name, PARAMS, n=3)
        raise SystemExit(f"Unknown parameter '{name}'." + (f" Did you mean: {', '.join(close)}?" if close else "")
                         + "  (python lab.py --list shows them all)")


def list_params():
    print(f"{'parameter':16s} {'default':>12s}  meaning")
    for k, (v, d) in PARAMS.items():
        print(f"{k:16s} {str(v):>12s}  {d}")
    print("\nmetrics you can plot with --metric:")
    for k, d in METRICS.items():
        print(f"  {k:16s} {d}")


def apply_params(u, P):
    """Push the parameters into the environment (no rebuild needed)."""
    u.thermal = ThreeChannelActuator(**{k: P[k] for k in MUSCLE_KEYS})
    u.grasp_current = P["grasp_current"]
    u.grasp_threshold = P["threshold"]
    u.grasp_confirm_steps = int(P["confirm_steps"])
    u.grasp_max_speed = P["max_speed"]
    u.grasp_hold_steps = 0  # the lab, not the environment, ends the hold
    u.water_drag = P["drag_k"] > 0.0
    u.drag_k, u.drag_cn, u.drag_ct = P["drag_k"], P["drag_cn"], P["drag_ct"]
    u.imu_mode = P["imu_mode"]
    u.imu_noise_scale = P["imu_noise_scale"]
    u.imu_nav_kwargs = dict(kp_a=P["imu_kp_a"], kp_m=P["imu_kp_m"], ki=0.0)
    u.make_imus(seed=int(P["seed"]))
    u.target_obs_noise_std = P["target_noise"]
    u.imu_rng = np.random.default_rng(int(P["seed"]))


def parse_channels(P):
    chans = [c.strip().upper() for c in str(P["channels"]).split("/") if c.strip()]
    if not chans or any(c not in CH for c in chans) or len(set(chans)) != len(chans):
        raise SystemExit(f"channels must be a '/'-separated list of BR, TR, TL without repeats, got '{P['channels']}'")
    return chans


def resolve_i_max(P, chans, reach, believed, u):
    """I_max per channel (amps), plus what the calibrated model suggests for this ball."""
    suggestion = None
    if reach is not None:
        u_ff, d_model = best_command(reach["Wg"], reach["b_max"], reach["t_max"], believed, reach["Un"])
        suggestion = (u.thermal.currents_for_command(u_ff), d_model)
    txt = str(P["i_max"]).strip()
    if txt.lower() == "auto":
        if suggestion is None:
            raise SystemExit("i_max=auto needs the calibration (python reach_ball.py --calibrate). "
                             "Or give amps, e.g. --set i_max=0.12/0.17")
        return np.array([suggestion[0][CH[c]] for c in chans]), suggestion
    vals = [float(x) for x in txt.split("/")]
    if len(vals) == 1:
        vals = vals * len(chans)
    if len(vals) != len(chans):
        raise SystemExit(f"i_max has {len(vals)} values but channels has {len(chans)}")
    return np.array(vals), suggestion


def channel_currents(P, chans, i_max, t, shift):
    """[I_BR, I_TR, I_TL] at time t: your flowchart's wave (or constant currents)."""
    out = np.zeros(3)
    N = len(chans)
    for i, name in enumerate(chans, start=1):
        if P["mode"] == "wave":
            out[CH[name]] = wave_current(i, N, t, i_max[i - 1], P["T"], P["eps"], shift)
        else:
            out[CH[name]] = i_max[i - 1]
    return out


# ------------------------------------------------------------------------ one run
def run_once(u, P, reach, record=True, rec_every=10, retract_tol=0.5, capture_radius=0.7):
    if P["mode"] not in ("wave", "constant"):
        raise SystemExit("mode must be wave or constant")
    apply_params(u, P)
    chans = parse_channels(P)
    believed = np.array([P["ball_y"], P["ball_z"]], dtype=float)
    ball = believed + np.array([P["ball_err_y"], P["ball_err_z"]], dtype=float)
    u.target_start_pos = [0.5, float(ball[0]), float(ball[1])]
    u.target_believed = [float(believed[0]), float(believed[1])]
    u.reset()
    moved_from = ensure_ball(u, ball, verbose=False)
    ball_sim = ball_in_sim(u)
    i_max, suggestion = resolve_i_max(P, chans, reach, believed, u)
    dt = u.action_time
    rest_tip = true_tip(u)

    shift = P["shift"]
    phase, t_trig, t_hold_end, t_release, brake_ch = 0, None, None, None, None
    next_adapt = P["adapt_interval"]
    held_end = None
    min_tip, t_min, min_body = np.inf, None, np.inf
    peak_I, t_back = 0.0, None
    prev_tip, max_sp, t_max_sp, max_est_err = None, 0.0, None, 0.0
    info, obs, rows, k = {}, None, [], 0
    d_est = float("nan")

    while True:
        t = k * dt
        if phase == 0 and t >= P["duration_s"]:
            break
        if phase == 1 and t >= t_hold_end:
            body_now = info.get("grasp_body_dist_now")
            held_end = bool(body_now is not None and body_now <= capture_radius)
            curling = 1 if u.thermal.m[1].a >= u.thermal.m[2].a else 2
            brake_ch = 3 - curling  # the other tip muscle
            u.release_grasp()
            phase, t_release = 2, t
            if P["retract_s"] <= 0:
                break
        if phase == 0:
            if P["adapt_gain"] != 0.0 and t >= next_adapt and not np.isnan(d_est):
                shift = float(np.clip(shift + P["adapt_gain"] * (d_est - P["threshold"]) * P["adapt_interval"],
                                      P["shift_min"], P["shift_max"]))
                next_adapt += P["adapt_interval"]
            currents = channel_currents(P, chans, i_max, t, shift)
        elif phase == 1:
            currents = np.zeros(3)  # the grasp reflex sets the currents
        else:
            if t - t_release >= P["retract_s"]:
                break
            currents = np.zeros(3)
            if P["brake_current"] > 0 and (t - t_release) < P["brake_s"]:
                currents[brake_ch] = P["brake_current"]

        obs, _, _, info = u.step(currents)
        tip = true_tip(u)
        d_true = float(np.linalg.norm(tip - ball))
        d_est = float(np.linalg.norm(obs[DIST]))
        body = float(u._true_body_target_dist())
        if prev_tip is not None:
            sp = float(np.linalg.norm(tip - prev_tip) / dt)
            if sp > max_sp:
                max_sp, t_max_sp = sp, t
        prev_tip = tip
        max_est_err = max(max_est_err, float(np.linalg.norm(obs[EST_TIP] - tip)))
        if d_true < min_tip:
            min_tip, t_min = d_true, t
        min_body = min(min_body, body)
        peak_I = max(peak_I, float(np.max(u.thermal._I)))
        if phase == 0 and info["grasped"]:
            phase, t_trig, t_hold_end = 1, t, t + P["hold_s"]
        if phase == 2 and t_back is None and np.linalg.norm(tip - rest_tip) <= retract_tol:
            t_back = t - t_release
        if record and k % rec_every == 0:
            rows.append(dict(t=t, shift=shift, phase=phase, I_BR=u.thermal._I[0], I_TR=u.thermal._I[1],
                             I_TL=u.thermal._I[2], T_BR=u.thermal.m[0].T, T_TR=u.thermal.m[1].T,
                             T_TL=u.thermal.m[2].T, a_BR=u.thermal.m[0].a, a_TR=u.thermal.m[1].a,
                             a_TL=u.thermal.m[2].a, tip_y=tip[0], tip_z=tip[1], est_y=obs[EST_TIP][0],
                             est_z=obs[EST_TIP][1], dist_true=d_true, dist_est=d_est, body=body))
        k += 1

    nan = float("nan")
    st = info.get("actuator", {})
    M = dict(min_tip_dist=min_tip, t_min_tip=nan if t_min is None else t_min, min_body_dist=min_body,
             t_trigger=nan if t_trig is None else t_trig,
             true_at_trigger=info.get("grasp_true_dist_at_trigger") if t_trig is not None else nan,
             est_at_trigger=info.get("grasp_est_dist") if t_trig is not None else nan,
             held_end=nan if held_end is None else float(held_end),
             t_retract=nan if t_back is None else t_back,
             heat=float(sum(st.get("i2t_A2s", [0.0]))), peak_I=peak_I,
             peak_T=max(m.T_max for m in u.thermal.m),
             violated=float(bool(any(st.get("over_time_limit", [False])) or any(x > 0 for x in st.get("over_current_s", [0])))),
             max_tip_speed=max_sp, max_est_error=max_est_err,
             est_err_at_trigger=info.get("grasp_est_tip_error") if t_trig is not None else nan,
             shift_final=shift, retract_ran=t_release is not None)
    ctx = dict(chans=chans, i_max=i_max, believed=believed, ball=ball, suggestion=suggestion, rest_tip=rest_tip,
               t_release=t_release, t_max_sp=t_max_sp, ball_sim=ball_sim, moved_from=moved_from)
    return M, rows, ctx


def report(P, M, ctx):
    chans, i_max = ctx["chans"], ctx["i_max"]
    print(f"\nBall at (y, z) = {ctx['believed'].round(2)}" +
          (f" (really at {ctx['ball'].round(2)})" if not np.allclose(ctx["ball"], ctx["believed"]) else ""))
    if ctx["moved_from"] is not None:
        print(f"WARNING: the ball in the simulator was at {ctx['moved_from'].round(2)}, not where you asked; it was moved. "
              f"(Tell me if you see this: it means the simulator was not placing the ball.)")
    elif ctx["ball_sim"] is not None:
        print(f"The ball in the simulator is at (y, z) = {ctx['ball_sim'].round(2)}.")
    if ctx["suggestion"] is not None:
        cur, d = ctx["suggestion"]
        print(f"For reference, the calibrated model says steady currents [BR, TR, TL] = {cur.round(3)} A "
              f"put the tip within {d:.2f} of this ball.")
    amps = ", ".join(f"{c} {a:.3f} A" for c, a in zip(chans, i_max))
    print(f"Wave: mode={P['mode']}, channels {'/'.join(chans)} (N={len(chans)}), I_max: {amps}; "
          f"T={P['T']} s, eps={P['eps']}, shift={P['shift']}" +
          (f" -> {M['shift_final']:.2f} at the end" if P["adapt_gain"] else ""))
    print(f"Reach: the true tip came within {M['min_tip_dist']:.2f} of the ball at {M['t_min_tip']:.1f} s "
          f"(the arm body within {M['min_body_dist']:.2f}).")
    print(f"Motion: top tip speed {M['max_tip_speed']:.2f} units/s (at {ctx['t_max_sp']:.1f} s); the IMU estimate of the "
          f"tip was off by up to {M['max_est_error']:.2f}" +
          ("" if np.isnan(M["est_err_at_trigger"]) else f" ({M['est_err_at_trigger']:.2f} at the grasp)") + ".")
    if M["max_tip_speed"] > 2.0:
        print("WARNING: the tip moved much faster than the heating alone can drive it, so the arm is probably "
              "swinging. The model has no water to damp it: try --set drag_k=0.01 and compare.")
    if np.isnan(M["t_trigger"]):
        print(f"Grasp: never triggered (threshold {P['threshold']} on the IMU-estimated distance).")
    else:
        print(f"Grasp: triggered at {M['t_trigger']:.1f} s (IMU estimate {M['est_at_trigger']:.2f}, true "
              f"{M['true_at_trigger']:.2f}); boosted {P['grasp_current']} A for {P['hold_s']} s; "
              f"{'still around the ball' if M['held_end'] == 1.0 else 'NOT around the ball'} at the end of the hold.")
        if ctx["t_release"] is not None:
            print("Retract: " + (f"the tip was back within 0.5 of rest {M['t_retract']:.1f} s after release."
                                 if not np.isnan(M["t_retract"]) else f"the tip did not return within {P['retract_s']} s."))
    print(f"Muscles: heat {M['heat']:.3f} A^2*s, peak current {M['peak_I']:.3f} A, peak temperature rise "
          f"{M['peak_T']:.2f} K; current guideline {'BROKEN' if M['violated'] else 'ok'}.")


# ----------------------------------------------------------------------- plotting
def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("(matplotlib is not installed, so no picture. Install it with:  pip install matplotlib)")
        return None


def plot_run(P, rows, M, ctx, path, show=False):
    plt = _plt()
    if plt is None or not rows:
        return
    g = lambda key: np.array([r[key] for r in rows])
    t = g("t")
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for name in ("BR", "TR", "TL"):
        ax[0, 0].plot(t, g("I_" + name), label=name)
    ax[0, 0].axhline(P["I_limit"], color="gray", ls=":", lw=1)
    ax[0, 0].set(title="current into each muscle", xlabel="time (s)", ylabel="amps")
    ax[0, 0].legend()
    for name in ("BR", "TR", "TL"):
        ax[0, 1].plot(t, g("a_" + name), label=f"{name} contraction")
    ax2 = ax[0, 1].twinx()
    for name in ("BR", "TR", "TL"):
        ax2.plot(t, g("T_" + name), ls="--", lw=0.8)
    ax[0, 1].set(title="contraction (solid) and temperature rise (dashed, right)", xlabel="time (s)", ylabel="contraction (0 to 1)")
    ax2.set_ylabel("K")
    ax[0, 1].legend(fontsize=8)
    ax[1, 0].plot(t, g("dist_true"), label="true tip to ball")
    ax[1, 0].plot(t, g("dist_est"), label="IMU-estimated tip to ball", alpha=0.7)
    ax[1, 0].plot(t, g("body"), label="nearest arm body point to ball", alpha=0.7)
    ax[1, 0].axhline(P["threshold"], color="gray", ls=":", lw=1)
    ax[1, 0].set(title="distance to the ball", xlabel="time (s)", ylabel="sim units")
    ax[1, 0].legend(fontsize=8)
    ph = g("phase")
    sc = ax[1, 1].scatter(g("tip_y"), g("tip_z"), c=ph, cmap="viridis", s=8)
    ax[1, 1].plot(*ctx["ball"], "o", color="green", ms=14, label="ball")
    ax[1, 1].plot(*ctx["rest_tip"], "k^", label="rest tip")
    ax[1, 1].set(title="tip path (purple reach, teal hold, yellow retract)", xlabel="y", ylabel="z", aspect="equal")
    ax[1, 1].legend(fontsize=8)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        if not np.isnan(M["t_trigger"]):
            a.axvline(M["t_trigger"], color="red", lw=1)
        if ctx["t_release"] is not None:
            a.axvline(ctx["t_release"], color="orange", lw=1)
    fig.suptitle(f"channels {'/'.join(ctx['chans'])}, mode {P['mode']}, shift {P['shift']}, eps {P['eps']}, T {P['T']}"
                 f"  (red line: grasp, orange: release)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"picture saved to {path}")
    if show:
        try:
            import matplotlib
            matplotlib.use("TkAgg", force=True)
            import matplotlib.pyplot as plt_show
            plt_show.show()
        except Exception as exc:  # no window available: the saved picture is enough
            print(f"(could not open a window: {exc}; open {path} instead)")


def write_rows(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"time series saved to {path}")


# -------------------------------------------------------------------------- scan
def plot_scan(keys, values, grid_metric, metric, path):
    plt = _plt()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    if len(keys) == 1:
        xs = np.arange(len(values[0]))
        ax.plot(xs, grid_metric[:, 0], "o-")
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in values[0]])
        ax.set(xlabel=keys[0], ylabel=metric)
    else:
        im = ax.imshow(grid_metric, origin="lower", aspect="auto")
        ax.set_xticks(range(len(values[1])))
        ax.set_xticklabels([str(v) for v in values[1]])
        ax.set_yticks(range(len(values[0])))
        ax.set_yticklabels([str(v) for v in values[0]])
        ax.set(xlabel=keys[1], ylabel=keys[0])
        for i in range(grid_metric.shape[0]):
            for j in range(grid_metric.shape[1]):
                ax.text(j, i, "-" if np.isnan(grid_metric[i, j]) else f"{grid_metric[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
        fig.colorbar(im, label=metric)
    ax.set_title(f"{metric}: {METRICS.get(metric, '')}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print(f"picture saved to {path}")


def do_scan(u, base, scans, metric, reach, prefix):
    keys = [k for k, _ in scans]
    values = [v for _, v in scans]
    combos = list(itertools.product(*values))
    print(f"scanning {' x '.join(f'{k} ({len(v)} values)' for k, v in scans)} = {len(combos)} runs; "
          f"metric shown: {metric}")
    results = []
    for n, combo in enumerate(combos, start=1):
        P = dict(base)
        P.update(dict(zip(keys, combo)))
        M, _, ctx = run_once(u, P, reach, record=False)
        results.append((combo, M))
        label = "  ".join(f"{k}={v}" for k, v in zip(keys, combo))
        trig = "no grasp" if np.isnan(M["t_trigger"]) else f"grasp {M['t_trigger']:.1f}s (true {M['true_at_trigger']:.2f})"
        print(f"  {n:3d}/{len(combos)}  {label:42s} closest {M['min_tip_dist']:.2f}@{M['t_min_tip']:.1f}s  {trig:30s} "
              f"heat {M['heat']:.2f}  peak {M['peak_I']:.3f} A  {'GUIDELINE BROKEN' if M['violated'] else 'ok'}")
    path = f"{prefix}_scan.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(base.keys()) + [m for m in METRICS])
        for combo, M in results:
            P = dict(base)
            P.update(dict(zip(keys, combo)))
            w.writerow([P[k] for k in base] + [M[m] for m in METRICS])
    print(f"all runs and metrics saved to {path}")
    shape = [len(v) for v in values] + ([1] if len(values) == 1 else [])
    grid_metric = np.array([M[metric] for _, M in results], dtype=float).reshape(shape)
    if len(keys) == 2:
        print(f"\n{metric} (rows: {keys[0]}, columns: {keys[1]})")
        print(f"{'':>14s}" + "".join(f"{str(v):>10s}" for v in values[1]))
        for i, a in enumerate(values[0]):
            print(f"{str(a):>14s}" + "".join(f"{('-' if np.isnan(x) else format(x, '.2f')):>10s}" for x in grid_metric[i]))
    plot_scan(keys, values, grid_metric, metric, f"{prefix}_scan.png")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Parameter lab for the octopus-arm reach-and-grasp model.")
    ap.add_argument("--list", action="store_true", help="list every parameter with its default and meaning")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="set a parameter (repeatable)")
    ap.add_argument("--scan", action="append", default=[], metavar="NAME=V1,V2,...", help="try several values (at most two scans)")
    ap.add_argument("--metric", default="min_tip_dist", help="what to tabulate and plot for a scan (see --list)")
    ap.add_argument("--render", action="store_true", help="show the PyBullet window (single run only)")
    ap.add_argument("--plot", action="store_true", help="single run: also show the picture in a window")
    ap.add_argument("--out", default="lab", help="prefix for the output files (default lab)")
    a = ap.parse_args()

    if a.list:
        list_params()
        return
    P = {k: v[0] for k, v in PARAMS.items()}
    for item in a.set:
        if "=" not in item:
            raise SystemExit(f"--set wants NAME=VALUE, got '{item}'")
        k, v = item.split("=", 1)
        check_name(k)
        P[k] = parse_value(k, v)
    scans = []
    for item in a.scan:
        if "=" not in item:
            raise SystemExit(f"--scan wants NAME=V1,V2,..., got '{item}'")
        k, v = item.split("=", 1)
        check_name(k)
        scans.append((k, [parse_value(k, x) for x in v.split(",")]))
    if len(scans) > 2:
        raise SystemExit("at most two --scan options")
    if a.metric not in METRICS:
        raise SystemExit(f"unknown metric '{a.metric}'; choose from: {', '.join(METRICS)}")

    try:
        reach = load_reach()
    except SystemExit:
        reach = None
        print("(no calibration found: i_max=auto is unavailable. For a better tip estimate run: python reach_ball.py --calibrate)")

    cfg = load_config()
    cfg.pop("target_start_func", None)
    cfg["actuator_model"] = "thermal"
    cfg["grasp_hold_steps"] = 0
    cfg["target_start_pos"] = [0.0, float(P["ball_y"]), float(P["ball_z"])]
    env, u = make_env(cfg, render=a.render and not scans)
    try:
        if scans:
            do_scan(u, P, scans, a.metric, reach, a.out)
        else:
            M, rows, ctx = run_once(u, P, reach)
            report(P, M, ctx)
            write_rows(rows, f"{a.out}_run.csv")
            plot_run(P, rows, M, ctx, f"{a.out}_run.png", show=a.plot)
            if a.render:
                input("Press Enter to close the window...")
    finally:
        env.close()


if __name__ == "__main__":
    main()
