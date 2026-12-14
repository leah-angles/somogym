"""Show what the thermal actuator model does. Needs only numpy.

    python actuator_demo.py

Every number printed depends on the PLACEHOLDER parameters in actuator_model.py
(time constants, dT_full, hysteresis width). Treat the output as the shape of
the behaviour, not as a prediction for the real arm, until those are fitted.
"""
import importlib.util
import os

import numpy as np

path = os.path.join("environments", "OctopusArm", "actuator_model.py")
if not os.path.exists(path):
    path = "actuator_model.py"
spec = importlib.util.spec_from_file_location("actuator_model", path)
am = importlib.util.module_from_spec(spec)
spec.loader.exec_module(am)

DT = 0.01  # s, one environment step


def run(act, schedule, seconds):
    """schedule(t) -> [I_BR, I_TR, I_TL]; returns arrays of time and (base, tip) torque."""
    n = int(seconds / DT)
    ts, tq = np.zeros(n), np.zeros((n, 2))
    for k in range(n):
        t = k * DT
        tq[k] = act.step(schedule(t), DT)
        ts[k] = t
    return ts, tq


def first_time(ts, y, cond):
    idx = np.where(cond(y))[0]
    return float(ts[idx[0]]) if len(idx) else float("nan")


def settle_time(ts, y, tol):
    """First time after which |y| stays within tol (not just the first dip under it)."""
    bad = np.where(np.abs(y) > tol)[0]
    return float(ts[bad[-1] + 1]) if len(bad) and bad[-1] + 1 < len(ts) else (0.0 if not len(bad) else float("nan"))


def main():
    P = am.MuscleParams()
    print(f"parameters: {P}\n")

    # 1) heating and cooling of one channel
    act = am.ThreeChannelActuator()
    I = 0.16
    ts, tq = run(act, lambda t: [I, 0, 0], 60)
    final = tq[-1, 0]
    print(f"1) BR at {I} A: steady rise {act.m[0].steady_T(I):.2f} K, torque {final:.1f} of {P.tau_max:.0f}")
    print(f"   time to 63% / 90% of the final torque: "
          f"{first_time(ts, tq[:, 0], lambda y: y >= 0.63 * final):.1f} s / "
          f"{first_time(ts, tq[:, 0], lambda y: y >= 0.90 * final):.1f} s")
    ts2, tq2 = run(act, lambda t: [0, 0, 0], 60)
    print(f"   after switching off, time to fall to 10%: "
          f"{first_time(ts2, tq2[:, 0], lambda y: y <= 0.10 * final):.1f} s\n")

    # 2) hysteresis: same temperature, different contraction on heating and cooling
    a1 = am.ThreeChannelActuator()
    m = a1.m[0]
    Ihigh = a1.current_for_activation(0.9)
    run(a1, lambda t: [Ihigh, 0, 0], 60)  # heat well past the middle
    # cool until the temperature equals the one a heating-only run reaches at s=0.5
    target_T = 0.5 * P.dT_full
    while m.T > target_T:
        a1.step([0, 0, 0], DT)
    a_cool = m.a
    b1 = am.ThreeChannelActuator()
    b1.set_equilibrium([np.sqrt(target_T / P.k_heat), 0, 0])
    print(f"2) at the same temperature ({target_T:.1f} K): contraction {b1.m[0].a:.2f} when heating, "
          f"{a_cool:.2f} when cooling (gap = hysteresis)\n")

    # 3) guideline monitor
    g = am.ThreeChannelActuator()
    run(g, lambda t: [0.17, 0, 0], 35)
    s = g.state()
    print(f"3) 0.17 A held for 35 s -> seconds at/above 0.15 A: {s['max_seconds_at_or_above_I_hold'][0]}, "
          f"over the 30 s rule: {s['over_time_limit'][0]}")
    g2 = am.ThreeChannelActuator()
    run(g2, lambda t: [0.18, 0, 0], 5)
    print(f"   0.18 A for 5 s -> seconds over the 0.17 A ceiling: {g2.state()['over_current_s'][0]}\n")

    # 4) braking the tip with the antagonist (your proposed fix for the thermal defect)
    print("4) tip braking: TR holds the tip at 60% contraction, then current is cut.")
    print("   Option: also heat TL for a few seconds. Time until the net tip torque stays under 5% of full,")
    print("   and how far it overshoots to the other side:")
    for pulse in (0.0, 2.0, 4.0, 6.0, 8.0):
        b = am.ThreeChannelActuator()
        I_tr = b.current_for_activation(0.6)
        b.set_equilibrium([0, I_tr, 0])
        I_p = b.current_for_activation(0.6)
        sched = lambda t, pulse=pulse, I_p=I_p: [0, 0, I_p if t < pulse else 0.0]
        tt, tqq = run(b, sched, 60)
        tip = tqq[:, 1]
        t5 = settle_time(tt, tip, 0.05 * P.tau_max)
        over = float(max(0.0, -tip.min())) / P.tau_max
        print(f"   TL pulse {pulse:.0f} s: {t5:5.1f} s to settle, overshoot {100 * over:4.1f}% of full torque")
    print()

    # 5) the wave versus everything at once
    print("5) wave (BR first, TR later, N=2) versus simultaneous; time for each channel to reach 50% contraction:")
    I_b = am.ThreeChannelActuator().current_for_activation(0.6)
    for label, eps in (("simultaneous", 0.0), ("wave eps=4", 4.0), ("wave eps=8", 8.0)):
        w = am.ThreeChannelActuator()
        sched = lambda t, eps=eps: [
            am.wave_current(1, 2, t, I_b, 5.0, eps, 3.0),
            am.wave_current(2, 2, t, I_b, 5.0, eps, 3.0), 0.0]
        tt, tqq = run(w, sched, 80)
        tb = first_time(tt, tqq[:, 0], lambda y: y >= 0.5 * 0.6 * P.tau_max)
        tp = first_time(tt, tqq[:, 1], lambda y: y >= 0.5 * 0.6 * P.tau_max)
        print(f"   {label:13s}: base {tb:5.1f} s, tip {tp:5.1f} s")
    print("   (the thermal model alone cannot make the wave faster; any speed-up comes from water drag, which is not modelled)")


if __name__ == "__main__":
    main()
