"""
imu_diagnose.py  --  how much of the tracker's error can be learned from past runs?

Put this file in the repo root next to imu_learn.py and lab.py.
Run it from there after imu_learn.py (needs imu_learning/imu_history.npz):

    python imu_diagnose.py [--dir environments\\OctopusArm\\imu_learning]

It uses LEAVE-ONE-RUN-OUT cross-validation: for each run, fit on all the OTHER
runs and test on this one.  That is the honest test of "train on previous runs,
help the current run".

Part 1  per-IMU angle error: how big, and how it splits into
          * a constant offset for the whole run   (partly learnable if it repeats)
          * slow wander within a run              (arm motion / dynamics)
          * fast jitter sample to sample          (noise, or sim vibration)
        and whether the cos/sin model removes it.
Part 2  tip error: chain model alone vs chain + learned residual, with and
        without the rest-pose offset.
"""
import argparse
import os

import numpy as np

try:  # normal place: the repo root, with imu_correction.py in environments/OctopusArm/
    from environments.OctopusArm.imu_correction import (
        tip_predict, angle_correction, fit_angle_model, fit_tip_model,
    )
except ImportError:  # or imu_correction.py sitting next to this script
    from imu_correction import (
        tip_predict, angle_correction, fit_angle_model, fit_tip_model,
    )


def find_dir(arg):
    if arg:
        return arg
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in (".git", "venv", ".venv", "__pycache__")]
        if "imu_history.npz" in files:
            return root
    raise SystemExit("imu_history.npz not found. Run imu_learn.py first, or pass --dir.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    a = ap.parse_args()
    d = np.load(os.path.join(find_dir(a.dir), "imu_history.npz"))
    est, true, run = d["est"], d["true"], d["run"]
    kin, tip = d["kin"], d["tip"]
    runs = np.unique(run)
    n = est.shape[1]
    err = est - true
    deg = np.degrees
    print("%d runs, %d samples, %d IMUs\n" % (len(runs), len(est), n))

    print("PART 1: angle error per IMU (degrees, RMS)")
    print(" IMU | total | run offset | slow wander | fast jitter | cos/sin fit removes (LOO)")
    for k in range(n):
        tot = np.sqrt(np.mean(err[:, k] ** 2))
        run_means = np.array([err[run == r, k].mean() for r in runs])
        off = np.sqrt(np.mean(run_means ** 2))
        jit, wander = [], []
        for r in runs:
            e = err[run == r, k]
            if len(e) < 5:
                continue
            jit.append(np.diff(e) / np.sqrt(2))
            sm = np.convolve(e, np.ones(5) / 5, mode="valid")
            wander.append(sm - sm.mean())
        jit = np.sqrt(np.mean(np.concatenate(jit) ** 2))
        wan = np.sqrt(np.mean(np.concatenate(wander) ** 2))
        raw_l, cor_l = [], []
        for r in runs:
            m = run == r
            W = fit_angle_model(est[~m], true[~m])
            c = np.array([angle_correction(W, est[m][i])[k] for i in range(m.sum())])
            raw_l.append(np.abs(err[m, k]))
            cor_l.append(np.abs(err[m, k] - c))
        raw_m, cor_m = np.concatenate(raw_l).mean(), np.concatenate(cor_l).mean()
        print(" %3d | %5.2f | %10.2f | %11.2f | %11.2f | %.2f -> %.2f deg"
              % (k, deg(tot), deg(off), deg(wan), deg(jit), deg(raw_m), deg(cor_m)))
    print("""
 How to read it:
   run offset  large and the cos/sin fit removes it  -> repeating sensor offset: learnable
   slow wander large                                  -> the sensor is reading the arm's own
                                                         acceleration / dynamics: not learnable
                                                         from angle alone; low-pass or gate it
   fast jitter large                                  -> sample-to-sample noise (sensor noise
                                                         or sim vibration): low-pass filter it
""")

    print("PART 2: tip error (units), leave-one-run-out")
    chain, resid, resid_off = [], [], []
    for r in runs:
        m = run == r
        if m.sum() < 3 or (~m).sum() < 100:
            continue
        Wt = fit_tip_model(est[~m], kin[~m], tip[~m])
        pred = kin[m] + tip_predict(Wt, est[m])
        off = tip[m][0] - pred[0]  # rest-pose offset from the first logged sample
        chain.append(np.linalg.norm(kin[m] - tip[m], axis=1).mean())
        resid.append(np.linalg.norm(pred - tip[m], axis=1).mean())
        resid_off.append(np.linalg.norm(pred + off - tip[m], axis=1).mean())
    if chain:
        print("  chain model alone               : %.3f" % np.mean(chain))
        print("  + learned residual              : %.3f" % np.mean(resid))
        print("  + learned residual + rest offset: %.3f   <- what the sim uses" % np.mean(resid_off))
    else:
        print("  not enough runs yet")


if __name__ == "__main__":
    main()
