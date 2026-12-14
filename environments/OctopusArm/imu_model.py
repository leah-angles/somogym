"""
imu_model.py  --  Pololu MinIMU-9 (9-DOF) model for the octopus-arm sim.

Drop into  environments/OctopusArm/imu_model.py

What the real board gives you (MinIMU-9 v6: LSM6DSO + LIS3MDL):
    3-axis accelerometer   (specific force, body frame)
    3-axis gyroscope       (angular rate,   body frame)
    3-axis magnetometer    (magnetic field, body frame)
  = 9 numbers per sample, per IMU.  It does NOT give position.  Position comes
  from (1) fusing the 9 numbers into an orientation, (2) rotating the
  accelerometer into the world frame and removing gravity, (3) integrating twice.

This file has three layers:
    MinIMU9        one simulated sensor: truth in -> raw 9 numbers out
    ImuNav         one on-board estimator: raw 9 numbers in -> orientation,
                   velocity, position out  (Mahony AHRS + dead reckoning)
    MinIMU9Array   N sensors + N estimators, with the PyBullet-facing glue

The estimator never sees the true state except ONE time: the rest pose at
power-on (initial position), exactly like measuring the arm's start pose once.

Units: sensors speak SI (m/s^2, rad/s, uT) like the real hardware.  The sim's
gravity is not 9.81 (you turned it down to a quarter), so sim accelerations are
multiplied by  G0/g_sim  on the way into the sensor and divided on the way out.
That keeps "noise and bias relative to gravity" equal to the real board's.
Sim lengths stay in sim units.
"""
import math
from dataclasses import dataclass

import numpy as np

G0 = 9.80665


# ----------------------------------------------------------------- helpers
def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _exp_so3(w):
    """Rotation vector (rad) -> rotation matrix (Rodrigues)."""
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + _skew(w)
    K = _skew(w / th)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def _log_so3(R):
    """Rotation matrix -> rotation vector (rad). Meant for small rotations."""
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    th = math.acos(c)
    if th < 1e-9:
        return 0.5 * v
    return th / (2.0 * math.sin(th)) * v


def _orthonormalize(R):
    u, _, vt = np.linalg.svd(R)
    return u @ vt


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _triad(up_w, b_w, up_b, b_b):
    """Body->world rotation from two vector pairs (accel/up and mag/field)."""
    def frame(v1, v2):
        t1 = _unit(v1)
        t2 = _unit(np.cross(v1, v2))
        return np.stack([t1, t2, np.cross(t1, t2)], axis=1)
    return frame(up_w, b_w) @ frame(up_b, b_b).T


# ---------------------------------------------------------- sensor datasheet
@dataclass
class MinIMU9Spec:
    """Pololu MinIMU-9 v6: LSM6DSO (accel+gyro) + LIS3MDL (mag).
    Noise densities and gyro zero-rate are from ST's LSM6DSO figures (70 ug/rtHz,
    3.8 mdps/rtHz, +-1 dps typ).  Accel zero-g (+-20 mg typ) and the LIS3MDL
    numbers are from memory, and the mag hard-iron std is a guess: check them."""
    # white noise
    accel_noise_density: float = 70e-6 * G0           # m/s^2 / sqrt(Hz)
    gyro_noise_density: float = math.radians(3.8e-3)  # rad/s / sqrt(Hz)
    mag_noise_rms: float = 0.32                       # uT  (3.2 mgauss)
    # turn-on offsets (1-sigma = half the typical +-range)
    accel_bias_std: float = 0.010 * G0                # m/s^2
    gyro_bias_std: float = math.radians(0.5)          # rad/s
    mag_bias_std: float = 2.0                         # uT   (hard iron, guess)
    # range / resolution (+-2 g, +-250 dps, +-4 gauss, 16 bit)
    accel_fs: float = 2.0 * G0
    gyro_fs: float = math.radians(250.0)
    mag_fs: float = 400.0
    accel_lsb: float = 0.061e-3 * G0
    gyro_lsb: float = math.radians(8.75e-3)
    mag_lsb: float = 100.0 / 6842.0


def _quant(x, fs, lsb):
    return np.round(np.clip(x, -fs, fs) / lsb) * lsb


# ------------------------------------------------------------ one sensor
class MinIMU9:
    def __init__(self, spec, dt, rng, noise_scale=1.0, mag_bias_std=None):
        self.spec = spec
        self.rng = rng
        bw = 0.5 / dt  # noise bandwidth = Nyquist of the sample rate
        k = float(noise_scale)
        self.k = k
        self.sig_a = k * spec.accel_noise_density * math.sqrt(bw)
        self.sig_g = k * spec.gyro_noise_density * math.sqrt(bw)
        self.sig_m = k * spec.mag_noise_rms
        self.b_a = k * rng.normal(0.0, spec.accel_bias_std, 3)
        self.b_g = k * rng.normal(0.0, spec.gyro_bias_std, 3)
        self.b_m = k * rng.normal(0.0, spec.mag_bias_std if mag_bias_std is None else mag_bias_std, 3)

    def sample(self, R_wb, omega_w, acc_w, g_vec, B_world):
        """R_wb: body->world.  omega_w: world angular velocity (rad/s).
        acc_w: world linear acceleration (m/s^2, SI-equivalent).
        g_vec: gravity vector (0,0,-G0).  B_world: field in uT.
        Returns (accel, gyro, mag) in the sensor's body frame."""
        s, r = self.spec, self.rng
        f_w = acc_w - g_vec                       # accelerometer reads specific force
        a = R_wb.T @ f_w + self.b_a + r.normal(0.0, self.sig_a, 3)
        w = R_wb.T @ omega_w + self.b_g + r.normal(0.0, self.sig_g, 3)
        m = R_wb.T @ B_world + self.b_m + r.normal(0.0, self.sig_m, 3)
        if self.k > 0.0:  # quantisation only for the "real" sensor
            a = _quant(a, s.accel_fs, s.accel_lsb)
            w = _quant(w, s.gyro_fs, s.gyro_lsb)
            m = _quant(m, s.mag_fs, s.mag_lsb)
        return a, w, m


# ------------------------------------------------------- one estimator
class ImuNav:
    """9-DOF AHRS (Mahony) + double integration.  All SI, world frame z-up."""

    def __init__(self, dt, B_world, kp_a=0.1, kp_m=0.05, ki=0.0, accel_gate=0.25,
                 fusion="static", integrate=False):
        """fusion 'static': orientation from the accel (gravity) + mag (field)
        every sample, no gyro, no memory (what armtrack.py does: drift-free).
        fusion 'mahony': gyro-driven filter corrected by accel/mag.
        integrate: also dead-reckon velocity and position (drifts badly)."""
        self.fusion, self.integrate = fusion, integrate
        self.dt = dt
        self.B_hat = _unit(np.asarray(B_world, float))  # field direction, known
        self.kp_a, self.kp_m, self.ki, self.gate = kp_a, kp_m, ki, accel_gate
        self.g = G0
        self.R = np.eye(3)
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.gyro_bias = np.zeros(3)
        self._ei = np.zeros(3)
        self.a_world = np.zeros(3)

    def power_on(self, a_samples, g_samples, m_samples, p0):
        """Arm held still at power-on: average, then
             gyro bias  = mean gyro   (it should read zero)
             orientation = TRIAD from mean accel (up) + mean mag (field)
        Accel bias CANNOT be removed this way (it is indistinguishable from
        tilt), so it stays and shows up as position drift."""
        a, g, m = (np.mean(x, axis=0) for x in (a_samples, g_samples, m_samples))
        self.g = float(np.linalg.norm(a))
        self.gyro_bias = g.copy()
        ez = np.array([0.0, 0.0, 1.0])
        self.R = _orthonormalize(_triad(ez, self.B_hat, _unit(a), _unit(m)))
        self.p = np.array(p0, float)
        self.v = np.zeros(3)
        self._ei = np.zeros(3)

    def update(self, a, w, m):
        dt = self.dt
        ez = np.array([0.0, 0.0, 1.0])
        if self.fusion == "static":
            if np.linalg.norm(a) > 1e-6 and np.linalg.norm(m) > 1e-6:
                self.R = _orthonormalize(_triad(ez, self.B_hat, _unit(a), _unit(m)))
        else:
            na = float(np.linalg.norm(a))
            e = np.zeros(3)
            if na > 1e-6:
                # trust the accel as a gravity reference only while |a| ~ g
                wa = max(0.0, 1.0 - abs(na - self.g) / (self.gate * self.g))
                e_a = wa * np.cross(a / na, self.R.T @ ez)
                e += self.kp_a * e_a
                self._ei += e_a * dt
            nm = float(np.linalg.norm(m))
            if nm > 1e-6:
                e_m = np.cross(m / nm, self.R.T @ self.B_hat)
                e += self.kp_m * e_m
                self._ei += e_m * dt
            w_c = (w - self.gyro_bias) + e + self.ki * self._ei
            self.R = _orthonormalize(self.R @ _exp_so3(w_c * dt))
        if self.integrate:  # dead reckoning
            a_w = self.R @ a - np.array([0.0, 0.0, self.g])   # remove gravity
            self.a_world = a_w
            self.p += self.v * dt + 0.5 * a_w * dt * dt
            self.v += a_w * dt
        return w - self.gyro_bias


# ------------------------------------------------- N sensors, sim-facing
class MinIMU9Array:
    def __init__(self, n, dt, seed, g_sim, noise_scale=1.0, spec=None,
                 B_world=(0.0, 20.0, -48.0), nav_kwargs=None, cal_s=1.0,
                 fusion="static", integrate=False, mag_calibrated=True,
                 mag_cal_residual=0.1, board_seed=None, run_bias_frac=0.2,
                 gyro_from_orientation=True):
        """B_world: Earth field in the sim world frame (uT), z up.  Default is
        roughly central Illinois (~52 uT, inclination ~67 deg down) with
        magnetic north along sim +y.  North along +y matters: the arm bends
        about x, so a field component along x would never change as it bends."""
        self.n, self.dt = n, dt
        self.rng = np.random.default_rng(int(seed))
        self.spec = spec or MinIMU9Spec()
        self.noise_scale = noise_scale
        self.s = G0 / float(g_sim)            # sim accel -> SI-equivalent accel
        self.B = np.asarray(B_world, float)
        self.g_vec = np.array([0.0, 0.0, -G0])
        self.nav_kwargs = nav_kwargs or {}
        self.n_cal = max(1, int(round(cal_s / dt)))
        # magcal.py leaves ~0.1 uT of offset (hard/soft iron fitted out)
        mbs = mag_cal_residual if mag_calibrated else None
        self.sensors = [MinIMU9(self.spec, dt, self.rng, noise_scale, mbs) for _ in range(n)]
        self.navs = [ImuNav(dt, self.B, fusion=fusion, integrate=integrate, **self.nav_kwargs)
                     for _ in range(n)]
        # Persistent board: the same physical sensors every run.  Their offsets
        # are drawn from board_seed (identical each run); each power-up adds a
        # small fresh part (run_bias_frac x the original spread), like turn-on
        # repeatability.  board_seed=None: brand-new random board every run.
        if board_seed is not None:
            brng = np.random.default_rng(int(board_seed))
            for S in self.sensors:
                base = [brng.normal(0.0, sd, 3) for sd in
                        (self.spec.accel_bias_std, self.spec.gyro_bias_std,
                         mag_cal_residual if mag_calibrated else self.spec.mag_bias_std)]
                fresh = [self.rng.normal(0.0, sd, 3) for sd in
                         (self.spec.accel_bias_std, self.spec.gyro_bias_std,
                          mag_cal_residual if mag_calibrated else self.spec.mag_bias_std)]
                kk = S.k
                S.b_a = kk * (base[0] + run_bias_frac * fresh[0])
                S.b_g = kk * (base[1] + run_bias_frac * fresh[1])
                S.b_m = kk * (base[2] + run_bias_frac * fresh[2])
        self.raw = np.zeros((n, 9))           # latest [ax ay az gx gy gz mx my mz]
        self._v_prev = [np.zeros(3) for _ in range(n)]
        self._gyro = np.zeros((n, 3))
        # A real gyro averages the rate over each sample interval internally. The
        # simulator's instantaneous link angular velocity, sampled once per control
        # step, aliases any fast solver vibration into a random walk when it is
        # integrated.  So by default the gyro reading is the AVERAGE rate over the
        # step, taken from the rotation between consecutive orientations.
        self.gyro_from_orientation = gyro_from_orientation
        self._R_prev = [np.eye(3) for _ in range(n)]

    # -- power-on: arm at rest, sensors sampled for cal_s seconds
    def power_on(self, R_list, p_list, v_list=None):
        """R_list: true body->world matrices at rest.  p_list: true positions at
        rest (sim units).  v_list: true velocities now (sim units/s), so the first
        finite-difference acceleration is not a spurious spike.  Called per reset()."""
        for k in range(self.n):
            S = self.sensors[k]
            A, Gy, M = [], [], []
            for _ in range(self.n_cal):
                a, g, m = S.sample(R_list[k], np.zeros(3), np.zeros(3), self.g_vec, self.B)
                A.append(a); Gy.append(g); M.append(m)
            self.navs[k].power_on(A, Gy, M, np.asarray(p_list[k], float) * self.s)
            self._v_prev[k] = np.zeros(3) if v_list is None else np.asarray(v_list[k], float)
            self._R_prev[k] = np.asarray(R_list[k], float).copy()
            self.raw[k] = np.concatenate([A[-1], Gy[-1], M[-1]])
            self._gyro[k] = 0.0

    # -- one control step
    def step(self, R_list, omega_list, vel_list, mag_extra_world=None):
        """vel_list: true world linear velocity (sim units/s) of each sensor.
        Acceleration is finite-differenced from it, like PyBullet gives us."""
        B = self.B if mag_extra_world is None else self.B + np.asarray(mag_extra_world, float)
        for k in range(self.n):
            v = np.asarray(vel_list[k], float)
            acc = (v - self._v_prev[k]) / self.dt * self.s
            self._v_prev[k] = v
            Rk = np.asarray(R_list[k], float)
            if self.gyro_from_orientation:
                w_b = _log_so3(self._R_prev[k].T @ Rk) / self.dt   # average body rate
                om = Rk @ w_b
            else:
                om = np.asarray(omega_list[k], float)
            self._R_prev[k] = Rk.copy()
            a, g, m = self.sensors[k].sample(Rk, om, acc, self.g_vec, B)
            self.raw[k] = np.concatenate([a, g, m])
            self._gyro[k] = self.navs[k].update(a, g, m)

    # -- what the controller may use
    def tilt_angles(self):
        """Bending-plane tilt of each IMU from the FUSED orientation (0 = up),
        unwrapped along the arm.  Same meaning as the old angle readings."""
        ang = [math.atan2(nv.R[1, 2], nv.R[2, 2]) for nv in self.navs]
        return np.unwrap(np.concatenate(([0.0], ang)))[1:]

    def gyro_x(self):
        return self._gyro[:, 0].copy()

    def position_sim(self, k):
        """Dead-reckoned position of IMU k, sim units (x, y, z)."""
        return self.navs[k].p / self.s

    def tip_sim(self, lever):
        """Tip (y, z) from the LAST imu: its integrated position plus a rigid
        lever along its own z axis (sim units)."""
        nv = self.navs[-1]
        return ((nv.p + nv.R[:, 2] * lever * self.s) / self.s)[1:3]


# ------------------------------------------------------------- self test
if __name__ == "__main__":
    # A point 6 units up an arm swinging +-1 rad about the x axis, 20 s,
    # sampled at 100 Hz.  Checks the maths, then shows realistic drift.
    dt, T, r, g_sim = 0.01, 20.0, 6.0, G0 / 4.0
    t = np.arange(0.0, T, dt)
    th = 0.5 * (1.0 - np.cos(2 * np.pi * t / T)) * 1.0      # 0 -> 1 -> 0 rad
    thd = np.gradient(th, dt)
    def Rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    Rs = [Rx(-a) for a in th]                                 # link z -> (0,sin th,cos th)
    pos = np.stack([np.zeros_like(t), r * np.sin(th), r * np.cos(th)], 1)
    vel = np.gradient(pos, dt, axis=0)
    om = np.stack([-thd, 0 * thd, 0 * thd], 1)

    def run(noise_scale, seed, **nk):
        arr = MinIMU9Array(1, dt, seed, g_sim, noise_scale=noise_scale, nav_kwargs=nk,
                           fusion="mahony", integrate=True)
        arr.power_on([Rs[0]], [pos[0]])
        err, tilt = [], []
        for i in range(1, len(t)):
            arr.step([Rs[i]], [om[i]], [vel[i]])
            err.append(np.linalg.norm(arr.position_sim(0) - pos[i]))
            tilt.append(abs(arr.tilt_angles()[0] - th[i]))
        err = np.array(err)
        return "pos err @5s/10s/20s = %.2f %.2f %.2f units, max tilt err %.3f rad" % (
            err[498], err[998], err[-1], max(tilt))

    print("1) math check, ideal sensors, no corrections:")
    print("   ", run(0.0, 0, kp_a=0, kp_m=0, ki=0))
    print("2) ideal sensors, default fusion (motion fools the accel a little):")
    print("   ", run(0.0, 0))
    print("3) real MinIMU-9 noise/bias, default fusion, 3 random boards:")
    for sd in range(3):
        print("   seed", sd, run(1.0, sd))
