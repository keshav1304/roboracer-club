"""Warp kernels for the batched gym: vehicle physics, LiDAR and scan pooling. One car per thread (physics), one beam
per thread (LiDAR), one bin per thread (pooling). They run on Warp's CPU device (tests) and on CUDA (training).

Everything here is a port of the CPU reference, which stays the judge:
  physics_step   vehicle.simulate, both models (twin and empirical), the steering port, slide/spin outputs and the wall
                 check every COLLISION_EVERY sub-steps, run as the env runs it: one segment up to the observation
                 time, a snapshot, then the rest of the control step (race_env_v2.RaceEnvV2._advance)
  lidar_scan     f1tenth_gym ScanSimulator2D.scan (commit bdaec14): ray marching on the map's distance field,
                 the 2000-entry sine/cosine table and its float beam index, out-of-map cells read as dt[-1, -1]
  pool_scan      contract.preprocess_scan / preprocess_scan_min (mean and min of the same 108 bins as
                 np.array_split cuts them), with the env's LiDAR noise and dropout

Float32 throughout, except where the CPU's float64 arithmetic decides a discrete event. Those are moved out of the
kernels and done exactly on the host (see sim.py): simulator time is an integer sub-step count, and command arrival,
segment ends, the empirical model's slide trigger and the slide-time sums are compared through the table of the
CPU's own float64 times (sim.time_table). The pose (x, y, heading) can be integrated with compensated (Kahan)
summation, so float32 does not lose the small per-sub-step increments against large coordinates and headings.

Layouts (columns):
  state  ST_* below, float32 [cars, NSG]
  params vehicle.NAMES (43) + EXTRA_* below, float32 [cars, NPG]
  out    OUT_* below, float32 [cars, NOUT]
  snap   rear-axle x, y, yaw and forward speed at the observation time, float32 [cars, 4]
"""
from __future__ import annotations

import warp as wp

wp.set_module_options({'enable_backward': False})     # forward only: faster builds, no adjoint code

# ---- layouts ---------------------------------------------------------------------------------------
ST_X, ST_Y, ST_PSI, ST_VX, ST_VY, ST_R, ST_STEER, ST_AX, ST_SLIDE, ST_OVER, ST_CX, ST_CY, ST_CPSI = range(13)
NSG = 13
NP_CPU = 43                       # len(vehicle.NAMES)
EXTRA_OVER_STEPS, EXTRA_LIMIT_DEG, EXTRA_RATE_DEG = 43, 44, 45
NPG = 46
OUT_COL, OUT_SF, OUT_SR, OUT_BETA, OUT_NSF1, OUT_NSR1, OUT_NSF2, OUT_NSR2 = range(8)
NOUT = 8
EV_SLOTS = 8                      # pending command events per car and channel (ring buffer)

G = wp.constant(9.81)
DT = wp.constant(0.00025)         # vehicle.DT_PHYS
COLLISION_EVERY = wp.constant(40)
E_SLOW_DRAG = wp.constant(0.249)
SLIDE_SLIP = wp.constant(4.0)
WHEELBASE = wp.constant(0.33)
HALF_L = wp.constant(0.29)        # contract.CAR_LENGTH / 2
HALF_W = wp.constant(0.155)       # contract.CAR_WIDTH / 2
RAD2DEG = wp.constant(57.29577951308232)
DEG2RAD = wp.constant(0.017453292519943295)
EVS = wp.constant(EV_SLOTS)


# ---- physics helpers (vehicle.py, line by line) -----------------------------------------------------
@wp.func
def curve(s: float, ext_s: float, ext_v: float, asy_s: float, asy_v: float):
    if s <= ext_s:
        t = s / ext_s
        return ext_v * t * (2.0 - t)
    if s >= asy_s:
        return asy_v
    t = (s - ext_s) / (asy_s - ext_s)
    return ext_v + (asy_v - ext_v) * t * t * (3.0 - 2.0 * t)


@wp.func
def front_grip(w: float, g_lo: float, d1: float, d2: float):
    w = wp.abs(w)
    if w <= d1:
        return 1.0
    if w >= d2:
        return g_lo
    return 1.0 + (g_lo - 1.0) * (w - d1) / (d2 - d1)


@wp.func
def autodrive_steer(S: float, c: float, rate_deg_s: float, limit_deg: float):
    if c > S / limit_deg:
        S = S - rate_deg_s * DT
        if S <= -c * limit_deg:
            S = -c * limit_deg
    else:
        S = S + rate_deg_s * DT
        if S >= -c * limit_deg:
            S = -c * limit_deg
    return S


@wp.func
def sgn(x: float):
    if x < 0.0:
        return -1.0
    return 1.0


@wp.func
def wall_hit(x: float, y: float, psi: float, wall: wp.array(dtype=wp.uint8), off: int, H: int, W: int,
             ox: float, oy: float, res: float):
    """vehicle._wall_hit: the 8 outline points of the collision box (corners and edge midpoints). wall[] is 1 where
    the CPU's edt <= margin (computed exactly on the host)."""
    c = wp.cos(psi)
    s = wp.sin(psi)
    hit = int(0)
    for i in range(3):
        for j in range(3):
            if i != 1 or j != 1:
                lx = float(i - 1) * HALF_L
                ly = float(j - 1) * HALF_W
                px = x + c * lx - s * ly
                py = y + s * lx + c * ly
                r = int((py - oy) / res)                  # truncation toward zero, as Python's int()
                q = int((px - ox) / res)
                if r < 0 or q < 0 or r >= H or q >= W:
                    hit = 1
                elif wall[off + r * W + q] != wp.uint8(0):
                    hit = 1
    return hit


@wp.func
def kahan_add(s: float, comp: float, inc: float):
    y = inc - comp
    t = s + y
    comp = (t - s) - y
    return wp.vec2(t, comp)


# ---- physics ---------------------------------------------------------------------------------------
@wp.kernel
def physics_step(st: wp.array2d(dtype=float), prm: wp.array2d(dtype=float), kabs: wp.array(dtype=wp.int32),
                 ev_s_k: wp.array2d(dtype=wp.int32), ev_s_v: wp.array2d(dtype=float),
                 ev_s_head: wp.array(dtype=wp.int32), ev_s_tail: wp.array(dtype=wp.int32),
                 ev_t_k: wp.array2d(dtype=wp.int32), ev_t_v: wp.array2d(dtype=float),
                 ev_t_head: wp.array(dtype=wp.int32), ev_t_tail: wp.array(dtype=wp.int32),
                 act: wp.array2d(dtype=float), n1: wp.array(dtype=wp.int32), n2: wp.array(dtype=wp.int32),
                 car_track: wp.array(dtype=wp.int32), wall: wp.array(dtype=wp.uint8),
                 g_off: wp.array(dtype=wp.int32), g_h: wp.array(dtype=wp.int32), g_w: wp.array(dtype=wp.int32),
                 g_ox: wp.array(dtype=float), g_oy: wp.array(dtype=float), g_res: wp.array(dtype=float),
                 check_walls: int, kahan: int,
                 out: wp.array2d(dtype=float), snap: wp.array2d(dtype=float)):
    """One control step of one car: n1[car] sub-steps (up to the observation), snapshot, n2[car] more. Stops at a
    wall hit like vehicle.simulate (the second segment is then skipped, as in the env)."""
    car = wp.tid()
    # parameters (read once)
    model = int(prm[car, 0])
    mu = prm[car, 1]
    sy = prm[car, 2]
    ext_s = prm[car, 3]
    ext_v = prm[car, 4]
    asy_s = prm[car, 5]
    asy_v = prm[car, 6]
    g_lo = prm[car, 7]
    d1 = prm[car, 8]
    d2 = prm[car, 9]
    k_us = prm[car, 10]
    k_couple = prm[car, 11]
    xpeak = prm[car, 12]
    a_drive = prm[car, 13]
    a_eb = prm[car, 14]
    a_brake = prm[car, 15]
    k_servo = prm[car, 16]
    v_per_thr = prm[car, 17]
    drag = prm[car, 18]
    ang_drag = prm[car, 19]
    m = prm[car, 20]
    iz = prm[car, 21]
    lf = prm[car, 22]
    lr = prm[car, 23]
    hcg = prm[car, 24]
    steer_rate = prm[car, 25]
    max_steer = prm[car, 28]
    e_a_hi = prm[car, 29]
    e_a_lo = prm[car, 30]
    e_d1 = prm[car, 31]
    e_d2 = prm[car, 32]
    e_a_slide = prm[car, 34]
    e_turn_drag = prm[car, 35]
    e_a_up = prm[car, 36]
    e_coast = prm[car, 37]
    e_coast_zero = prm[car, 38]
    e_k_speed = prm[car, 39]
    e_v_per_thr = prm[car, 40]
    rear_grip = prm[car, 41]
    front_peak = prm[car, 42]
    over_steps = prm[car, 43]
    limit_deg = prm[car, 44]
    rate_deg = prm[car, 45]
    L = lf + lr
    # state
    x = st[car, 0]
    y = st[car, 1]
    psi = st[car, 2]
    vx = st[car, 3]
    vy = st[car, 4]
    r = st[car, 5]
    steer = st[car, 6]
    ax = st[car, 7]
    slide = st[car, 8]
    over = st[car, 9]
    cx = st[car, 10]
    cy = st[car, 11]
    cpsi = st[car, 12]
    k = kabs[car]
    c_steer = act[car, 0]
    thr = act[car, 1]
    hs = ev_s_head[car]
    ts = ev_s_tail[car]
    ht = ev_t_head[car]
    tt = ev_t_tail[car]
    # track
    tr = car_track[car]
    off = g_off[tr]
    H = g_h[tr]
    W = g_w[tr]
    ox = g_ox[tr]
    oy = g_oy[tr]
    res = g_res[tr]
    # outputs (zeroed by the host each control step)
    col = float(0.0)
    o_sf = float(0.0)
    o_sr = float(0.0)
    o_beta = float(0.0)
    nsf1 = float(0.0)
    nsr1 = float(0.0)
    nsf2 = float(0.0)
    nsr2 = float(0.0)
    m1 = n1[car]
    ntot = m1 + n2[car]
    kk = int(0)                                           # sub-steps since this segment started (wall check phase)
    seg = int(0)
    snapped = int(0)
    for j in range(ntot):
        if j == m1:
            snap[car, 0] = x - lr * wp.cos(psi)
            snap[car, 1] = y - lr * wp.sin(psi)
            snap[car, 2] = psi
            snap[car, 3] = vx
            snapped = 1
            seg = 1
            kk = 0
        # commands that have arrived by now
        while hs < ts and k >= ev_s_k[car, hs % EVS]:
            c_steer = ev_s_v[car, hs % EVS]
            hs += 1
        while ht < tt and k >= ev_t_k[car, ht % EVS]:
            thr = ev_t_v[car, ht % EVS]
            ht += 1
        nsf = float(0.0)
        nsr = float(0.0)
        if model == 0:
            steer = autodrive_steer(steer, c_steer, rate_deg, limit_deg)
            wheel = -steer * DEG2RAD
            # _twin_derivs
            vxp = wp.max(vx, 0.0)
            a_req = float(0.0)
            if thr <= 0.0:
                if vxp > 0.05:
                    a_req = -mu * a_brake
                else:
                    a_req = -vxp / 0.01
            else:
                a_req = k_servo * (v_per_thr * thr - vxp)
                a_req = wp.min(mu * a_drive, wp.max(-mu * a_eb, a_req))
            nf = wp.max(0.05 * m * G, m * (G * lr - ax * hcg) / L)
            nr = wp.max(0.05 * m * G, m * (G * lf + ax * hcg) / L)
            fx = m * a_req
            fxf = fx * nf / (nf + nr)
            fxr = fx - fxf
            vxs = wp.max(vxp, 0.1)
            w_eff = wp.atan(k_us * wp.tan(wheel))
            af = w_eff - wp.atan2(vy + lf * r, vxs)
            ar = -wp.atan2(vy - lr * r, vxs)
            gf = front_grip(wheel, g_lo, d1, d2)
            uf = wp.min(1.0, wp.abs(fxf) / wp.max(1e-6, mu * xpeak * nf))
            ur = wp.min(1.0, wp.abs(fxr) / wp.max(1e-6, mu * xpeak * nr))
            cfc = wp.sqrt(wp.max(0.0, 1.0 - k_couple * uf * uf))
            crc = wp.sqrt(wp.max(0.0, 1.0 - k_couple * ur * ur))
            ext_f = ext_v * gf * front_peak
            fyf = sgn(af) * mu * sy * nf * curve(wp.abs(af), ext_s, ext_f, asy_s, wp.min(asy_v, ext_f)) * cfc
            fyr = sgn(ar) * mu * sy * rear_grip * nr * curve(wp.abs(ar), ext_s, ext_v, asy_s, asy_v) * crc
            cw = wp.cos(wheel)
            sw = wp.sin(wheel)
            fx_b = fxf * cw - fyf * sw + fxr
            fy_b = fxf * sw + fyf * cw + fyr
            mz = lf * (fxf * sw + fyf * cw) - lr * fyr
            dvx = fx_b / m + vy * r - drag * vxp
            dvy = fy_b / m - vxp * r - drag * vy
            dr = mz / iz - ang_drag * r
            # integrate
            vxn = wp.max(0.0, vx + DT * dvx)
            vyn = vy + DT * dvy
            rn = r + DT * dr
            wb = wp.min(1.0, wp.max(0.0, vxn - 1.0))
            if wb < 1.0:
                r_k = vxn * wp.tan(wp.atan(k_us * wp.tan(wheel))) / L
                rn = wb * rn + (1.0 - wb) * r_k
                vyn = wb * vyn + (1.0 - wb) * lr * r_k
            ax = dvx
            vx = vxn
            vy = vyn
            r = rn
            sf = wp.abs(af) / ext_s
            sr = wp.abs(ar) / ext_s
            if vx > 1.0:
                o_sf = wp.max(o_sf, sf)
                o_sr = wp.max(o_sr, sr)
                beta_kin = wp.atan(lr / L * k_us * wp.tan(wheel))
                beta = wp.abs(wp.atan2(vy, vx) - beta_kin)
                o_beta = wp.max(o_beta, beta)
                if sf > SLIDE_SLIP:
                    nsf = 1.0
                if sr > SLIDE_SLIP:
                    nsr = 1.0
        else:
            # empirical model (race_env.py of the first gym)
            target = c_steer * max_steer
            wheel = -steer * DEG2RAD
            stp = steer_rate * DT
            wheel = wheel + wp.min(stp, wp.max(-stp, target - wheel))
            steer = -wheel * RAD2DEG
            v = vx
            steer_eff = wheel
            if v >= 0.5:
                aw = wp.abs(wheel)
                dem = v * v * wp.tan(aw) / WHEELBASE
                if slide > 0.5:
                    if dem < e_a_slide:
                        slide = 0.0
                else:
                    lim = float(0.0)
                    if aw <= e_d1:
                        lim = e_a_hi
                    elif aw >= e_d2:
                        lim = e_a_lo
                    else:
                        lim = e_a_hi + (e_a_lo - e_a_hi) * (aw - e_d1) / (e_d2 - e_d1)
                    if dem > lim:
                        over = over + 1.0                  # counted in sub-steps, compared with the host's exact count
                    else:
                        over = 0.0
                    if over >= over_steps:
                        slide = 1.0
                        over = 0.0
                if slide > 0.5 and dem > e_a_slide:
                    steer_eff = sgn(wheel) * wp.atan(e_a_slide * WHEELBASE / (v * v))
                else:
                    steer_eff = sgn(wheel) * wp.atan(k_us * wp.tan(aw))
            else:
                slide = 0.0
            acc = float(0.0)
            if thr > 0.0:
                acc = wp.max(-(e_coast + E_SLOW_DRAG * v), wp.min(e_a_up, e_k_speed * (e_v_per_thr * thr - v)))
            else:
                if v > 0.05:
                    acc = -(e_coast_zero + E_SLOW_DRAG * v)
                else:
                    acc = -v / 0.01
            if v > 0.5:
                acc = acc - e_turn_drag * wp.abs(wheel)
            v = wp.max(0.0, v + DT * acc)
            rr = v * wp.tan(steer_eff) / WHEELBASE
            vx = v
            vy = lr * rr
            r = rr
            ax = acc
            if slide > 0.5:
                nsf = 1.0
                o_sf = wp.max(o_sf, 3.0)
        if seg == 0:
            nsf1 += nsf
            nsr1 += nsr
        else:
            nsf2 += nsf
            nsr2 += nsr
        # pose
        c = wp.cos(psi)
        s = wp.sin(psi)
        dx = DT * (vx * c - vy * s)
        dy = DT * (vx * s + vy * c)
        dpsi = DT * r
        if kahan != 0:
            a = kahan_add(x, cx, dx)
            x = a[0]
            cx = a[1]
            a = kahan_add(y, cy, dy)
            y = a[0]
            cy = a[1]
            a = kahan_add(psi, cpsi, dpsi)
            psi = a[0]
            cpsi = a[1]
        else:
            x = x + dx
            y = y + dy
            psi = psi + dpsi
        k += 1
        kk += 1
        if check_walls != 0 and kk % COLLISION_EVERY == 0:
            if wall_hit(x, y, psi, wall, off, H, W, ox, oy, res) != 0:
                col = 1.0
                break
    if snapped == 0:
        snap[car, 0] = x - lr * wp.cos(psi)
        snap[car, 1] = y - lr * wp.sin(psi)
        snap[car, 2] = psi
        snap[car, 3] = vx
    st[car, 0] = x
    st[car, 1] = y
    st[car, 2] = psi
    st[car, 3] = vx
    st[car, 4] = vy
    st[car, 5] = r
    st[car, 6] = steer
    st[car, 7] = ax
    st[car, 8] = slide
    st[car, 9] = over
    st[car, 10] = cx
    st[car, 11] = cy
    st[car, 12] = cpsi
    kabs[car] = k
    act[car, 0] = c_steer
    act[car, 1] = thr
    ev_s_head[car] = hs
    ev_t_head[car] = ht
    out[car, 0] = col
    out[car, 1] = o_sf
    out[car, 2] = o_sr
    out[car, 3] = o_beta
    out[car, 4] = nsf1
    out[car, 5] = nsr1
    out[car, 6] = nsf2
    out[car, 7] = nsr2


# ---- LiDAR -----------------------------------------------------------------------------------------
@wp.func
def dt_at(x: float, y: float, dt: wp.array(dtype=float), off: int, H: int, W: int, ox: float, oy: float,
          res: float):
    """laser_models.distance_transform with the origin's rotation 0: out of the map reads dt[-1, -1]."""
    xt = x - ox
    yt = y - oy
    if xt < 0.0 or xt >= float(W) * res or yt < 0.0 or yt >= float(H) * res:
        return dt[off + H * W - 1]
    return dt[off + int(yt / res) * W + int(xt / res)]


@wp.kernel
def lidar_scan(pose: wp.array2d(dtype=float), car_track: wp.array(dtype=wp.int32), dt: wp.array(dtype=float),
               g_off: wp.array(dtype=wp.int32), g_h: wp.array(dtype=wp.int32), g_w: wp.array(dtype=wp.int32),
               g_ox: wp.array(dtype=float), g_oy: wp.array(dtype=float), g_res: wp.array(dtype=float),
               sines: wp.array(dtype=float), cosines: wp.array(dtype=float), n_beams: int, theta_dis: int,
               angle_min: wp.float64, theta_inc: wp.float64, eps: float, max_range: float, max_iter: int,
               ranges: wp.array2d(dtype=float), iters: wp.array2d(dtype=wp.int32)):
    """laser_models.get_scan / trace_ray, one beam per thread. pose = LiDAR x, y, yaw. The beam's index into the
    sine table is worked out in float64 like the CPU's (it accumulates the increment, this multiplies it)."""
    tid = wp.tid()
    car = tid // n_beams
    b = tid - car * n_beams
    tr = car_track[car]
    off = g_off[tr]
    H = g_h[tr]
    W = g_w[tr]
    ox = g_ox[tr]
    oy = g_oy[tr]
    res = g_res[tr]
    dis = wp.float64(theta_dis)
    two_pi = wp.float64(6.283185307179586)
    ti = dis * (wp.float64(pose[car, 2]) + angle_min) / two_pi
    ti = ti - wp.trunc(ti / dis) * dis                     # np.fmod
    while ti < wp.float64(0.0):
        ti = ti + dis
    ti = ti + wp.float64(b) * theta_inc
    while ti >= dis:
        ti = ti - dis
    idx = int(ti)
    s = sines[idx]
    c = cosines[idx]
    x = pose[car, 0]
    y = pose[car, 1]
    d = dt_at(x, y, dt, off, H, W, ox, oy, res)
    total = d
    n = int(0)
    while d > eps and total <= max_range and n < max_iter:
        x = x + d * c
        y = y + d * s
        d = dt_at(x, y, dt, off, H, W, ox, oy, res)
        total = total + d
        n += 1
    if total > max_range:
        total = max_range
    ranges[car, b] = wp.clamp(total, 0.0, max_range)          # ScanSimulator2D.scan clips to [min, max]
    iters[car, b] = n


@wp.kernel
def pool_scan(ranges: wp.array2d(dtype=float), n_beams: int, n_bins: int, max_range: float,
              noise: wp.array(dtype=float), dropout: wp.array(dtype=float), seed: int,
              mean_out: wp.array2d(dtype=float), min_out: wp.array2d(dtype=float)):
    """The env's sensor model, then contract.preprocess_scan and preprocess_scan_min, one bin per thread: ranges +
    N(0, noise[car]), a dropped beam reads max_range (probability dropout[car]), clip to [0, max_range], then the
    mean and the min of each bin / max_range. Bins as np.array_split cuts them (the first n % bins one longer)."""
    tid = wp.tid()
    car = tid // n_bins
    j = tid - car * n_bins
    base = n_beams // n_bins
    extra = n_beams - base * n_bins
    start = j * base + wp.min(j, extra)
    cnt = base
    if j < extra:
        cnt = base + 1
    sd = noise[car]
    pd = dropout[car]
    acc = float(0.0)
    lo = float(max_range)
    for i in range(cnt):
        b = start + i
        v = ranges[car, b]
        if sd > 0.0 or pd > 0.0:
            rng = wp.rand_init(seed, car * n_beams + b)
            if sd > 0.0:
                v = v + sd * wp.randn(rng)
            if pd > 0.0:
                if wp.randf(rng) < pd:
                    v = max_range
        if wp.isnan(v):
            v = max_range
        v = wp.clamp(v, 0.0, max_range)
        acc += v
        lo = wp.min(lo, v)
    mean_out[car, j] = acc / float(cnt) / max_range
    min_out[car, j] = lo / max_range


# ---- LiDAR in float64 (optional) -------------------------------------------------------------------
# float32 ray marching lands in the neighbouring cell on about 1.4e-4 of beams (one cell, 5 cm: the position after
# many steps rounds differently; a float32 emulation of trace_ray reproduces every such beam). This variant marches in
# float64 on a float64 distance field and matches ScanSimulator2D beam for beam. It costs fp64 arithmetic, which is
# slow on consumer GPUs: measure before training with it.
@wp.func
def dt_at64(x: wp.float64, y: wp.float64, dt: wp.array(dtype=wp.float64), off: int, H: int, W: int,
            ox: wp.float64, oy: wp.float64, res: wp.float64):
    xt = x - ox
    yt = y - oy
    if xt < wp.float64(0.0) or xt >= wp.float64(W) * res or yt < wp.float64(0.0) or yt >= wp.float64(H) * res:
        return dt[off + H * W - 1]
    return dt[off + int(yt / res) * W + int(xt / res)]


@wp.kernel
def lidar_scan64(pose: wp.array2d(dtype=wp.float64), car_track: wp.array(dtype=wp.int32),
                 dt: wp.array(dtype=wp.float64), g_off: wp.array(dtype=wp.int32), g_h: wp.array(dtype=wp.int32),
                 g_w: wp.array(dtype=wp.int32), g_ox: wp.array(dtype=wp.float64), g_oy: wp.array(dtype=wp.float64),
                 g_res: wp.array(dtype=wp.float64), sines: wp.array(dtype=wp.float64),
                 cosines: wp.array(dtype=wp.float64), n_beams: int, theta_dis: int, angle_min: wp.float64,
                 theta_inc: wp.float64, eps: wp.float64, max_range: wp.float64, max_iter: int,
                 ranges: wp.array2d(dtype=float), iters: wp.array2d(dtype=wp.int32)):
    tid = wp.tid()
    car = tid // n_beams
    b = tid - car * n_beams
    tr = car_track[car]
    off = g_off[tr]
    H = g_h[tr]
    W = g_w[tr]
    ox = g_ox[tr]
    oy = g_oy[tr]
    res = g_res[tr]
    dis = wp.float64(theta_dis)
    two_pi = wp.float64(6.283185307179586)
    ti = dis * (pose[car, 2] + angle_min) / two_pi
    ti = ti - wp.trunc(ti / dis) * dis
    while ti < wp.float64(0.0):
        ti = ti + dis
    ti = ti + wp.float64(b) * theta_inc
    while ti >= dis:
        ti = ti - dis
    idx = int(ti)
    s = sines[idx]
    c = cosines[idx]
    x = pose[car, 0]
    y = pose[car, 1]
    d = dt_at64(x, y, dt, off, H, W, ox, oy, res)
    total = d
    n = int(0)
    while d > eps and total <= max_range and n < max_iter:
        x = x + d * c
        y = y + d * s
        d = dt_at64(x, y, dt, off, H, W, ox, oy, res)
        total = total + d
        n += 1
    if total > max_range:
        total = max_range
    if total < wp.float64(0.0):
        total = wp.float64(0.0)
    ranges[car, b] = float(total)
    iters[car, b] = n


# ---- trap labels (run17) ---------------------------------------------------------------------------
@wp.kernel
def trap_dirs(pose: wp.array2d(dtype=wp.float64), car_track: wp.array(dtype=wp.int32),
              ranges: wp.array2d(dtype=float), trap: wp.array(dtype=wp.uint8), g_off: wp.array(dtype=wp.int32),
              g_h: wp.array(dtype=wp.int32), g_w: wp.array(dtype=wp.int32), g_ox: wp.array(dtype=wp.float64),
              g_oy: wp.array(dtype=wp.float64), g_res: wp.array(dtype=wp.float64), has_trap: wp.array(dtype=wp.uint8),
              bin_mid: wp.array(dtype=wp.int32), bin_ang: wp.array(dtype=wp.float64), rays: wp.array(dtype=wp.float64),
              n_bins: int, out: wp.array2d(dtype=wp.uint8)):
    """race_env_v2.trap_directions, one LiDAR bin per thread: 1 if the bin's middle beam, sampled every 0.05 m out to
    (not including) its range, crosses a trap cell. pose = LiDAR x, y, yaw in float64, ranges = the scan before noise.
    Cells as the CPU finds them: int() of (p - origin) / res (truncation, so -1 < v < 0 reads row or column 0)."""
    tid = wp.tid()
    car = tid // n_bins
    j = tid - car * n_bins
    tr = car_track[car]
    hit = wp.uint8(0)
    if has_trap[tr] != wp.uint8(0):
        off = g_off[tr]
        H = g_h[tr]
        W = g_w[tr]
        ox = g_ox[tr]
        oy = g_oy[tr]
        res = g_res[tr]
        a = pose[car, 2] + bin_ang[j]
        ca = wp.cos(a)
        sa = wp.sin(a)
        reach = wp.float64(ranges[car, bin_mid[j]])
        lx = pose[car, 0]
        ly = pose[car, 1]
        for i in range(rays.shape[0]):
            d = rays[i]
            if d >= reach:
                break
            px = lx + ca * d
            py = ly + sa * d
            r = int((py - oy) / res)
            c = int((px - ox) / res)
            if r >= 0 and c >= 0 and r < H and c < W:
                if trap[off + r * W + c] != wp.uint8(0):
                    hit = wp.uint8(1)
                    break
    out[car, j] = hit
