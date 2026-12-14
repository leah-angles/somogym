"""Thermal model of the three Joule-heated muscles (BR, TR, TL).

Replaces the simulator's "torque ramps at a fixed rate" stand-in with:

    current I  ->  heat  ->  temperature rise T  ->  contraction a  ->  torque

  1. Heat:        steady T = k_heat * I^2 ; T approaches it with time constant
                  tau_heat when heating and tau_cool when cooling.
  2. Contraction: s = T / dT_full (clipped to 0..1) goes through a hysteresis
                  loop: on heating a = (s - w) / (1 - w), on cooling
                  a = s / (1 - w), with w = hyst_width (0 = no hysteresis).
  3. Torque:      BR gives +tau_max * a_BR to the base portion. TR and TL pull
                  the tip portion opposite ways: tip torque = tau_max*(a_TR - a_TL).
                  A muscle only pulls, so every channel is one-sided.

Sign convention (same as the simulator): positive base torque and positive tip
torque bend toward -y, so BR and TR are on the same side and TL on the other.

!!! MOST NUMBERS BELOW ARE PLACEHOLDERS, NOT MEASUREMENTS !!!
Only two have a source:
  * k_heat: anchored to the 4-sensor guide's estimate of 3-6 K for a bare TCPA
    at 0.2 A (4.5 K / 0.04 A^2 = 112.5 K/A^2). sleeve and the water change it.
  * I_limit, I_hold, t_limit: your own guideline, 0.15-0.17 A for 30 s or less.
Everything else (tau_heat, tau_cool, dT_full, hyst_width) must be fitted. See
fit notes at the bottom of this file.

The guideline flags are a monitor of YOUR rule, not a physical burnout model.
"""
import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass
class MuscleParams:
    k_heat: float = 112.5     # K per A^2   (anchored, see above)
    tau_heat: float = 5.0     # s           PLACEHOLDER: heating time constant
    tau_cool: float = 10.0    # s           PLACEHOLDER: cooling time constant
    dT_full: float = 5.0      # K           PLACEHOLDER: rise at which the muscle is fully contracted
    hyst_width: float = 0.10  # 0..1        PLACEHOLDER: heating vs cooling gap, as a fraction of dT_full
    tau_max: float = 50.0     # sim torque units at full contraction (= old command 1.0)
    I_limit: float = 0.17     # A           guideline ceiling
    I_hold: float = 0.15      # A           guideline: at or above this, no longer than t_limit
    t_limit: float = 30.0     # s


class ThermalMuscle:
    def __init__(self, params):
        assert 0.0 <= params.hyst_width < 1.0, "hyst_width must be in [0, 1)"
        self.p = params
        self._r = params.hyst_width / 2.0  # play-operator half width
        self.reset()

    def reset(self):
        self.T = 0.0            # temperature rise above the water, K
        self._play = self._r    # internal hysteresis state (rest value)
        self.a = 0.0            # contraction, 0..1
        self.i2t = 0.0          # integral of I^2 dt (A^2 s): heat delivered, up to a factor R
        self.hold_time = 0.0    # consecutive seconds at or above I_hold
        self.max_hold_time = 0.0
        self.over_current_s = 0.0
        self.T_max = 0.0

    def _update_activation(self):
        s = min(max(self.T / self.p.dT_full, 0.0), 1.0)
        r = self._r
        self._play = max(s - r, min(s + r, self._play))
        self.a = min(max((self._play - r) / (1.0 - 2.0 * r), 0.0), 1.0)

    def step(self, current, dt):
        I = max(float(current), 0.0)
        T_ss = self.p.k_heat * I * I
        tau = self.p.tau_heat if T_ss >= self.T else self.p.tau_cool
        self.T += (T_ss - self.T) * (1.0 - math.exp(-dt / tau))
        self._update_activation()
        # bookkeeping for the guideline monitor
        self.i2t += I * I * dt
        self.T_max = max(self.T_max, self.T)
        if I > self.p.I_limit + 1e-9:
            self.over_current_s += dt
        if I >= self.p.I_hold:
            self.hold_time += dt
            self.max_hold_time = max(self.max_hold_time, self.hold_time)
        else:
            self.hold_time = 0.0
        return self.a

    def steady_T(self, current):
        return self.p.k_heat * max(float(current), 0.0) ** 2

    def set_equilibrium(self, current):
        """Jump to the settled state for a constant current, reached by heating from rest."""
        self.reset()
        self.T = self.steady_T(current)
        self._update_activation()


class ThreeChannelActuator:
    names = ("BR", "TR", "TL")

    def __init__(self, params=None, **overrides):
        self.params = replace(params or MuscleParams(), **overrides)
        self.m = [ThermalMuscle(self.params) for _ in range(3)]
        self._I = np.zeros(3)

    def reset(self):
        for m in self.m:
            m.reset()
        self._I = np.zeros(3)

    def step(self, currents, dt):
        """Advance dt seconds with currents (A) for [BR, TR, TL]. Returns (base, tip) torque."""
        currents = np.asarray(currents, dtype=float).flatten()
        assert currents.shape == (3,), "currents must be [I_BR, I_TR, I_TL]"
        a = [m.step(i, dt) for m, i in zip(self.m, currents)]
        self._I = currents
        t = self.params.tau_max
        return np.array([t * a[0], t * (a[1] - a[2])])

    # ---- helpers for controllers
    def current_for_activation(self, a, compensate=True):
        """Steady current that reaches contraction a on the heating branch.

        compensate=True also covers the hysteresis gap, so heating from rest
        lands on a (not on a lower value).
        """
        if a <= 0.0:
            return 0.0
        w = self.params.hyst_width
        s = a * (1.0 - w) + w if compensate else a
        return math.sqrt(s * self.params.dT_full / self.params.k_heat)

    def currents_for_command(self, cmd):
        """(base >= 0, tip signed) command in old torque-fraction units -> [I_BR, I_TR, I_TL]."""
        b, t = float(cmd[0]), float(cmd[1])
        f = self.current_for_activation
        return np.array([f(max(b, 0.0)), f(max(t, 0.0)), f(max(-t, 0.0))])

    def set_equilibrium(self, currents):
        currents = np.asarray(currents, dtype=float).flatten()
        for m, i in zip(self.m, currents):
            m.set_equilibrium(i)
        self._I = currents

    def settled(self, tol=0.03):
        """True when every channel is within tol*dT_full of its steady temperature."""
        return all(
            abs(m.steady_T(i) - m.T) < tol * self.params.dT_full
            for m, i in zip(self.m, self._I)
        )

    def grasp_currents(self, I_grasp, prefer_positive):
        """Currents for the grasp reflex.

        Base: hold the temperature it has now (current whose steady rise equals
        the present rise). Tip: boost the channel that is already curling; if
        neither is, use the side given by prefer_positive. The other tip channel
        is switched off so it cools.
        """
        base_hold = math.sqrt(max(self.m[0].T, 0.0) / self.params.k_heat)
        aR, aL = self.m[1].a, self.m[2].a
        if aR - aL > 0.05:
            positive = True
        elif aL - aR > 0.05:
            positive = False
        else:
            positive = bool(prefer_positive)
        return np.array([base_hold, I_grasp if positive else 0.0, 0.0 if positive else I_grasp])

    def state(self):
        return {
            "T_K": [round(m.T, 3) for m in self.m],
            "activation": [round(m.a, 3) for m in self.m],
            "i2t_A2s": [round(m.i2t, 4) for m in self.m],
            "over_current_s": [round(m.over_current_s, 2) for m in self.m],
            "max_seconds_at_or_above_I_hold": [round(m.max_hold_time, 1) for m in self.m],
            "over_time_limit": [m.max_hold_time > self.params.t_limit for m in self.m],
        }


def wave_current(i, N, t, I_max, T_scale, eps, dt_shift=0.0):
    """The flowchart's wave: I_i(t) = I_max * sqrt(1 / (1 + exp(-(t/T - (i/N)*eps + dt)))).

    The sigmoid is inside the square root, so the Joule power I^2 follows the
    sigmoid itself. i = channel (1..N), eps = wave speed, dt_shift shifts all
    channels equally (it times the wave; it does not choose a side).
    Which channel gets which i (BR, TR, TL) is still an open design question.
    """
    x = t / T_scale - (i / N) * eps + dt_shift
    x = max(min(x, 60.0), -60.0)
    return I_max * math.sqrt(1.0 / (1.0 + math.exp(-x)))


# ---------------------------------------------------------------------------
# HOW TO FIT THE PLACEHOLDERS (no simulator needed)
#   tau_heat, tau_cool: apply a constant current (e.g. 0.16 A) to ONE muscle
#       until it stops changing, then switch it off. Fit exp(-t/tau) to the
#       rise and to the fall of whatever you can measure (muscle temperature,
#       or the tip angle from the IMU). Do it submerged.
#   dT_full and k_heat: measure the steady temperature rise (or steady tip
#       angle) at 3 or more currents. k_heat is the slope of T against I^2.
#       dT_full is the rise at which the bend stops growing.
#   hyst_width: heat to a mid value and cool to the same temperature; the gap
#       between the two branches, divided by dT_full, is hyst_width.
# ---------------------------------------------------------------------------
