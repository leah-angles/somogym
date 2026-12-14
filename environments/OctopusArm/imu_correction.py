"""
imu_correction.py  --  learn the tracker's errors from past runs, correct future runs.

Copy next to imu_model.py (environments/OctopusArm/).

Every run logs, against ground truth (the camera on the real arm):
    raw angle of each IMU, true angle of each IMU,
    the tip from the kinematic chain model alone ("kin"), the true tip.
Before each new run the model is refitted from ALL past runs.  Two modes:

  mode "tip"   (default)  hybrid, like the real tracker's "model + GP":
        tip = chain model(raw angles) + residual(raw angles) + rest-pose offset
        residual = ridge regression on degree-2 features of the 4 angles,
        trained on (true tip - chain tip).  Fixes whatever the chain model gets
        wrong for the shapes the arm actually takes, and any repeating sensor error.
  mode "angle"  per-IMU angle correction  c0 + c1 cos + c2 sin  (physical shape of
        a constant accelerometer offset).  Fixes only repeating per-sensor error.

What it can NOT fix: white noise, and whatever changes at every power-up or
with the arm's motion (the accelerometer reading the arm's own acceleration).
imu_diagnose.py measures how much of your error is learnable.

Files in `directory`:
    imu_history.npz   all logged samples
    imu_runs.csv      one summary row per run (the learning curve)
"""
import atexit
import csv
import os

import numpy as np


def _tip_features(a):
    """1, the angles, and all products of two angles."""
    a = np.atleast_2d(np.asarray(a, float))
    cols = [np.ones(len(a))] + [a[:, i] for i in range(a.shape[1])]
    for i in range(a.shape[1]):
        for j in range(i, a.shape[1]):
            cols.append(a[:, i] * a[:, j])
    return np.stack(cols, axis=1)


def _angle_phi(th, harmonics):
    th = np.asarray(th, float)
    f = [np.ones_like(th), np.cos(th), np.sin(th)]
    for k in range(2, harmonics + 1):
        f += [np.cos(k * th), np.sin(k * th)]
    return np.stack(f, axis=-1)


def fit_angle_model(est, true, harmonics=1, ridge=1e-4):
    """est, true: (M, n) -> W (n, F)."""
    n = est.shape[1]
    F = _angle_phi(est[:, 0], harmonics).shape[-1]
    W = np.zeros((n, F))
    lam = ridge * len(est)
    for k in range(n):
        Phi = _angle_phi(est[:, k], harmonics)
        W[k] = np.linalg.solve(Phi.T @ Phi + lam * np.eye(F), Phi.T @ (est[:, k] - true[:, k]))
    return W


def angle_correction(W, raw, harmonics=1):
    raw = np.asarray(raw, float)
    return np.array([_angle_phi(raw[k], harmonics) @ W[k] for k in range(len(raw))])


def fit_tip_model(est, kin, tip, ridge=1e-2, margin=0.1):
    """est (M,n) raw angles, kin/tip (M,2).  Ridge regression of (tip - kin) on
    degree-2 angle features.  Also remembers the ranges it was trained on so that
    predictions can be kept inside them (no wild extrapolation on new shapes)."""
    Phi = _tip_features(est)
    lam = ridge * len(est)
    reg = lam * np.eye(Phi.shape[1])
    reg[0, 0] = 0.0  # do not shrink the constant term
    resid = tip - kin
    span = resid.max(0) - resid.min(0)
    return dict(
        W=np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ resid),
        lo=est.min(0) - margin, hi=est.max(0) + margin,
        rlo=resid.min(0) - 0.1 * span, rhi=resid.max(0) + 0.1 * span,
    )


def tip_predict(model, est):
    """Predicted (tip - kin) for angles est (n,) or (M,n); inputs and outputs are
    clipped to the training range."""
    a = np.clip(np.atleast_2d(np.asarray(est, float)), model["lo"], model["hi"])
    return np.clip(_tip_features(a) @ model["W"], model["rlo"], model["rhi"])


class ImuLearner:
    def __init__(self, directory, n, mode="tip", harmonics=1, ridge=1e-4,
                 tip_ridge=1e-2, subsample=5, apply=True, record=True,
                 min_rows=50, tip_min_rows=150, tip_min_runs=5):
        self.dir = directory
        os.makedirs(directory, exist_ok=True)
        self.n, self.mode, self.h = n, mode, int(harmonics)
        self.ridge, self.tip_ridge = float(ridge), float(tip_ridge)
        self.subsample, self.apply, self.record = int(subsample), apply, record
        self.min_rows, self.tip_min_rows = min_rows, tip_min_rows
        self.tip_min_runs = tip_min_runs  # don't use the tip model before this many runs
        self.hist_path = os.path.join(directory, "imu_history.npz")
        self.runs_path = os.path.join(directory, "imu_runs.csv")
        self.est = np.zeros((0, n))
        self.true = np.zeros((0, n))
        self.kin = np.zeros((0, 2))
        self.tip = np.zeros((0, 2))
        self.run_id = np.zeros(0, int)
        if os.path.exists(self.hist_path):
            d = np.load(self.hist_path)
            if "kin" in d.files and d["est"].shape[1] == n:
                self.est, self.true, self.run_id = d["est"], d["true"], d["run"]
                self.kin, self.tip = d["kin"], d["tip"]
            else:
                print("WARNING: imu_history.npz is from an older version or a different "
                      "number of IMUs; ignoring it (use --fresh to remove it)")
        self.n_runs = int(self.run_id.max()) + 1 if len(self.run_id) else 0
        self.W = None
        self.Wt = None
        self._fit()
        self._clear()
        atexit.register(self.end_run)

    # ---------------------------------------------------------------- model
    def _fit(self):
        self.W = self.Wt = None
        if len(self.est) >= self.min_rows:
            self.W = fit_angle_model(self.est, self.true, self.h, self.ridge)
        if len(self.est) >= self.tip_min_rows and len(np.unique(self.run_id)) >= self.tip_min_runs:
            self.Wt = fit_tip_model(self.est, self.kin, self.tip, self.tip_ridge)

    @property
    def active(self):
        """Angle correction in use."""
        return self.mode == "angle" and self.apply and self.W is not None

    @property
    def tip_active(self):
        """Tip residual model in use."""
        return self.mode == "tip" and self.apply and self.Wt is not None

    def correction(self, raw_angles):
        """Predicted angle error per IMU (subtract it). Zero unless mode 'angle'."""
        if not self.active:
            return np.zeros(self.n)
        return angle_correction(self.W, raw_angles, self.h)

    def tip_residual(self, raw_angles):
        """Predicted (true tip - chain tip), shape (2,). Zero unless mode 'tip'."""
        if not self.tip_active:
            return np.zeros(2)
        return tip_predict(self.Wt, raw_angles)[0]

    # ------------------------------------------------------------- logging
    def _clear(self):
        self._rows = []
        self._i = 0

    def begin_run(self):
        self._clear()

    def log(self, raw, corrected, true, tip_est, tip_true, kin_tip):
        """Call every control step; keeps every `subsample`-th."""
        if not self.record:
            return
        self._i += 1
        if self._i % self.subsample:
            return
        self._rows.append((np.array(raw, float), np.array(corrected, float),
                           np.array(true, float), np.array(tip_est, float),
                           np.array(tip_true, float), np.array(kin_tip, float)))

    def end_run(self):
        """Save this run, write its summary row, refit. Safe to call twice."""
        if not self._rows:
            return
        raw = np.array([r[0] for r in self._rows])
        cor = np.array([r[1] for r in self._rows])
        tru = np.array([r[2] for r in self._rows])
        tip_est = np.array([r[3] for r in self._rows])
        tip_true = np.array([r[4] for r in self._rows])
        kin = np.array([r[5] for r in self._rows])
        e_used = np.linalg.norm(tip_est - tip_true, axis=1)
        e_chain = np.linalg.norm(kin - tip_true, axis=1)
        run = self.n_runs
        row = dict(
            run=run,
            mode=self.mode,
            correction_on=int(self.active or self.tip_active),
            trained_on_runs=run if (self.active or self.tip_active) else 0,
            angle_err_raw_deg=float(np.degrees(np.abs(raw - tru).mean())),
            angle_err_used_deg=float(np.degrees(np.abs(cor - tru).mean())),
            tip_err_chain_only=float(e_chain.mean()),
            tip_err_mean=float(e_used.mean()),
            tip_err_max=float(e_used.max()),
            samples=len(raw),
        )
        new = not os.path.exists(self.runs_path)
        with open(self.runs_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.est = np.vstack([self.est, raw])
        self.true = np.vstack([self.true, tru])
        self.kin = np.vstack([self.kin, kin])
        self.tip = np.vstack([self.tip, tip_true])
        self.run_id = np.concatenate([self.run_id, np.full(len(raw), run)])
        np.savez(self.hist_path, est=self.est, true=self.true, kin=self.kin,
                 tip=self.tip, run=self.run_id)
        self.n_runs += 1
        self._fit()
        self._clear()

    def reset_learning(self):
        """Forget everything (delete history and summary)."""
        for pth in (self.hist_path, self.runs_path):
            if os.path.exists(pth):
                os.remove(pth)
        self.est = np.zeros((0, self.n))
        self.true = np.zeros((0, self.n))
        self.kin = np.zeros((0, 2))
        self.tip = np.zeros((0, 2))
        self.run_id = np.zeros(0, int)
        self.n_runs, self.W, self.Wt = 0, None, None
        self._clear()


# ------------------------------------------------------------- self test
if __name__ == "__main__":
    # Leave-one-run-out check of both models on synthetic data where the chain
    # model has a shape-dependent error (like a tip map fitted to other motion)
    # plus a repeating accelerometer offset.  Not a substitute for your sim.
    rng = np.random.default_rng(0)
    n_runs, rows = 14, 200
    bias = rng.normal(0, 0.012, (4, 2))          # repeating per-sensor tilt offset (rad)

    def make_run(r):
        amp = rng.uniform(0.3, 2.4, 3)
        t = np.linspace(0, 1, rows)[:, None]
        true = np.stack([0.15 * amp[0] * t[:, 0], 0.4 * amp[1] * t[:, 0],
                         0.7 * amp[2] * t[:, 0], amp[0] * 0.5 * t[:, 0] + amp[2] * 0.4 * t[:, 0]], 1)
        est = true + bias[:, 0] * np.cos(true) + bias[:, 1] * np.sin(true) \
            + rng.normal(0, 0.003, true.shape)
        # "true tip" differs from the chain estimate by a smooth shape-dependent term
        kin = np.stack([6 * np.sin(est[:, 3]), 6 * np.cos(est[:, 3])], 1)
        tip = kin + np.stack([0.4 * est[:, 1] * est[:, 2] - 0.3 * est[:, 3] ** 2,
                              -0.35 * est[:, 2] ** 2 + 0.2 * est[:, 0]], 1)
        return est, true, kin, tip

    runs = [make_run(r) for r in range(n_runs)]
    print("leave-one-run-out, synthetic data (units):")
    res = {"chain": [], "tip": []}
    angle_res = {"raw": [], "angle": []}
    for k in range(n_runs):
        tr = [runs[j] for j in range(n_runs) if j != k]
        E = np.vstack([a[0] for a in tr]); T = np.vstack([a[1] for a in tr])
        K = np.vstack([a[2] for a in tr]); P = np.vstack([a[3] for a in tr])
        e, t_, kin, tip = runs[k]
        Wt = fit_tip_model(E, K, P)
        res["chain"].append(np.linalg.norm(kin - tip, axis=1).mean())
        res["tip"].append(np.linalg.norm(kin + tip_predict(Wt, e) - tip, axis=1).mean())
        W = fit_angle_model(E, T)
        corr = np.array([angle_correction(W, e[i]) for i in range(len(e))])
        angle_res["raw"].append(np.degrees(np.abs(e - t_).mean()))
        angle_res["angle"].append(np.degrees(np.abs(e - corr - t_).mean()))
    print("  tip error, chain model only : %.3f" % np.mean(res["chain"]))
    print("  tip error, + learned residual: %.3f" % np.mean(res["tip"]))
    print("  angle error raw -> corrected (deg): %.3f -> %.3f"
          % (np.mean(angle_res["raw"]), np.mean(angle_res["angle"])))
