"""Metal versions of kernels.py for Apple GPUs, through PyTorch MPS (torch.mps.compile_shader). Same kernels, same
layouts, one car / beam / bin per thread as in Warp; torch tensors on 'mps' in and out, launched on torch's MPS
stream (no host copies).

  physics_step   kernels.physics_step line by line (both models, the steering port, slide / spin outputs, the wall
                 check every COLLISION_EVERY sub-steps of a segment, the observation snapshot, Kahan pose sums)
  lidar_scan     kernels.lidar_scan (float32 ray marching). The beam's index into the 2000-entry sine table is a
                 float64 number on the CPU; Metal has no float64, so it is worked out here in double-float
                 arithmetic (a float32 pair, about 48 bits), which picks the same table entry as the CPU except
                 within ~1e-11 of an entry boundary. There is no float64 LiDAR (kernels.lidar_scan64) on Metal.
  pool_scan      kernels.pool_scan. The noise draws use a PCG hash and Box-Muller, not Warp's generator: same
                 distributions, other samples (as Warp's already differ from the CPU env's).
  trap_dirs      kernels.trap_dirs in float32 (Warp: float64 pose and angles). The ray sample distances are passed as
                 float32 pairs so "sample distance >= the beam's range" is decided as in float64.
  step_counts    sub-step counts of the two segments of a control step from float32-pair times (see sim.py,
                 TorchPhysics on 'mps'): the integer part of the exact timing that the CUDA path does with float64
                 torch.searchsorted.

The Metal compiler runs without fast math here (checked in test_gpu.py: the Kahan sums survive and isnan works), and
the transcendental functions are called from metal::precise.
"""
from __future__ import annotations

import torch

# the Warp kernels' layouts (kernels.py; sim.py checks they agree when Warp is installed)
NSG, NPG, NOUT, EV_SLOTS = 13, 46, 8, 8

SRC = r'''
#include <metal_stdlib>
using namespace metal;

#define PSIN(x) precise::sin(x)
#define PCOS(x) precise::cos(x)
#define PTAN(x) precise::tan(x)
#define PATAN(x) precise::atan(x)
#define PATAN2(y, x) precise::atan2(y, x)
#define PSQRT(x) precise::sqrt(x)

constant float G = 9.81f;
constant float DT = 0.00025f;
constant int COLLISION_EVERY = 40;
constant float E_SLOW_DRAG = 0.249f;
constant float SLIDE_SLIP = 4.0f;
constant float WHEELBASE = 0.33f;
constant float HALF_L = 0.29f;
constant float HALF_W = 0.155f;
constant float RAD2DEG = 57.29577951308232f;
constant float DEG2RAD = 0.017453292519943295f;
constant int EVS = @EVS@;
constant int NSG = @NSG@;
constant int NPG = @NPG@;
constant int NOUT = @NOUT@;

// ---- double-float (float32 pair) arithmetic -------------------------------------------------------
inline float2 two_sum(float a, float b) { float s = a + b; float bb = s - a; float e = (a - (s - bb)) + (b - bb); return float2(s, e); }
inline float2 quick_two_sum(float a, float b) { float s = a + b; float e = b - (s - a); return float2(s, e); }
inline float2 two_prod(float a, float b) { float p = a * b; float e = fma(a, b, -p); return float2(p, e); }
inline float2 df_add(float2 a, float2 b) {
    float2 s = two_sum(a.x, b.x); float2 t = two_sum(a.y, b.y);
    s.y += t.x; s = quick_two_sum(s.x, s.y); s.y += t.y; return quick_two_sum(s.x, s.y);
}
inline float2 df_mul(float2 a, float2 b) { float2 p = two_prod(a.x, b.x); p.y += a.x * b.y + a.y * b.x; return quick_two_sum(p.x, p.y); }
inline bool df_lt0(float2 a) { return a.x < 0.0f || (a.x == 0.0f && a.y < 0.0f); }
inline bool df_gt0(float2 a) { return a.x > 0.0f || (a.x == 0.0f && a.y > 0.0f); }
inline bool df_ge(float2 a, float c) { return a.x > c || (a.x == c && a.y >= 0.0f); }
inline int df_floor(float2 a) { float f = floor(a.x); if (f == a.x && a.y < 0.0f) f -= 1.0f; return int(f); }

// smallest n >= 0 with n * DT >= a - margin (seconds), a = hi + lo, margin in sub-steps (4e-6 = the CPU's 1e-9 s)
inline int ceil_steps(float2 a, float margin) {
    float2 u = two_prod(a.x, 4000.0f);
    u.y += a.y * 4000.0f;
    u = quick_two_sum(u.x, u.y);
    float fl = floor(u.x);
    float f = (u.x - fl) + u.y - margin;
    int n = int(fl) + (f > 0.0f ? 1 : 0);
    return max(n, 0);
}

kernel void step_counts(device const float* dt_hi [[buffer(0)]], device const float* dt_lo [[buffer(1)]],
                        device const float* to_hi [[buffer(2)]], device const float* to_lo [[buffer(3)]],
                        device int* n1 [[buffer(4)]], device int* n2 [[buffer(5)]], constant int& n [[buffer(6)]],
                        uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    float2 t_obs = float2(to_hi[i], to_lo[i]);
    n1[i] = ceil_steps(t_obs, 4e-6f);
    float2 rest = df_add(float2(dt_hi[i], dt_lo[i]), float2(-t_obs.x, -t_obs.y));
    n2[i] = df_gt0(rest) ? ceil_steps(rest, 4e-6f) : 0;
}

// smallest n >= 0 with n * DT >= a (no margin): command delays and the slide trigger, from float32 values
kernel void delay_counts(device const float* a [[buffer(0)]], device int* out [[buffer(1)]], constant int& n [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (int(i) >= n) return;
    out[i] = ceil_steps(float2(a[i], 0.0f), 0.0f);
}

// ---- physics helpers (vehicle.py / kernels.py, line by line) ---------------------------------------
inline float curve(float s, float ext_s, float ext_v, float asy_s, float asy_v) {
    if (s <= ext_s) { float t = s / ext_s; return ext_v * t * (2.0f - t); }
    if (s >= asy_s) return asy_v;
    float t = (s - ext_s) / (asy_s - ext_s);
    return ext_v + (asy_v - ext_v) * t * t * (3.0f - 2.0f * t);
}
inline float front_grip(float w, float g_lo, float d1, float d2) {
    w = fabs(w);
    if (w <= d1) return 1.0f;
    if (w >= d2) return g_lo;
    return 1.0f + (g_lo - 1.0f) * (w - d1) / (d2 - d1);
}
inline float autodrive_steer(float S, float c, float rate_deg_s, float limit_deg) {
    if (c > S / limit_deg) {
        S = S - rate_deg_s * DT;
        if (S <= -c * limit_deg) S = -c * limit_deg;
    } else {
        S = S + rate_deg_s * DT;
        if (S >= -c * limit_deg) S = -c * limit_deg;
    }
    return S;
}
inline float sgn(float x) { return x < 0.0f ? -1.0f : 1.0f; }
inline int wall_hit(float x, float y, float psi, device const uchar* wall, int off, int H, int W, float ox, float oy, float res) {
    float c = PCOS(psi);
    float s = PSIN(psi);
    int hit = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (i != 1 || j != 1) {
                float lx = float(i - 1) * HALF_L;
                float ly = float(j - 1) * HALF_W;
                float px = x + c * lx - s * ly;
                float py = y + s * lx + c * ly;
                int r = int((py - oy) / res);
                int q = int((px - ox) / res);
                if (r < 0 || q < 0 || r >= H || q >= W) hit = 1;
                else if (wall[off + r * W + q] != 0) hit = 1;
            }
        }
    }
    return hit;
}
inline float2 kahan_add(float s, float comp, float inc) {
    float y = inc - comp;
    float t = s + y;
    comp = (t - s) - y;
    return float2(t, comp);
}

kernel void physics_step(device float* st [[buffer(0)]], device const float* prm [[buffer(1)]],
                         device int* kabs [[buffer(2)]],
                         device const int* ev_s_k [[buffer(3)]], device const float* ev_s_v [[buffer(4)]],
                         device int* ev_s_head [[buffer(5)]], device const int* ev_s_tail [[buffer(6)]],
                         device const int* ev_t_k [[buffer(7)]], device const float* ev_t_v [[buffer(8)]],
                         device int* ev_t_head [[buffer(9)]], device const int* ev_t_tail [[buffer(10)]],
                         device float* act [[buffer(11)]], device const int* n1 [[buffer(12)]],
                         device const int* n2 [[buffer(13)]], device const int* car_track [[buffer(14)]],
                         device const uchar* wall [[buffer(15)]], device const int* g_off [[buffer(16)]],
                         device const int* g_h [[buffer(17)]], device const int* g_w [[buffer(18)]],
                         device const float* g_ox [[buffer(19)]], device const float* g_oy [[buffer(20)]],
                         device const float* g_res [[buffer(21)]], constant int& check_walls [[buffer(22)]],
                         constant int& kahan [[buffer(23)]], constant int& n_cars [[buffer(24)]],
                         device float* out [[buffer(25)]], device float* snap [[buffer(26)]],
                         uint tid [[thread_position_in_grid]]) {
    int car = int(tid);
    if (car >= n_cars) return;
    device const float* P = prm + car * NPG;
    int model = int(P[0]);
    float mu = P[1], sy = P[2], ext_s = P[3], ext_v = P[4], asy_s = P[5], asy_v = P[6], g_lo = P[7], d1 = P[8];
    float d2 = P[9], k_us = P[10], k_couple = P[11], xpeak = P[12], a_drive = P[13], a_eb = P[14], a_brake = P[15];
    float k_servo = P[16], v_per_thr = P[17], drag = P[18], ang_drag = P[19], m = P[20], iz = P[21], lf = P[22];
    float lr = P[23], hcg = P[24], steer_rate = P[25], max_steer = P[28], e_a_hi = P[29], e_a_lo = P[30];
    float e_d1 = P[31], e_d2 = P[32], e_a_slide = P[34], e_turn_drag = P[35], e_a_up = P[36], e_coast = P[37];
    float e_coast_zero = P[38], e_k_speed = P[39], e_v_per_thr = P[40], rear_grip = P[41], front_peak = P[42];
    float over_steps = P[43], limit_deg = P[44], rate_deg = P[45];
    float L = lf + lr;
    device float* S = st + car * NSG;
    float x = S[0], y = S[1], psi = S[2], vx = S[3], vy = S[4], r = S[5], steer = S[6], ax = S[7], slide = S[8];
    float over = S[9], cx = S[10], cy = S[11], cpsi = S[12];
    int k = kabs[car];
    float c_steer = act[car * 2 + 0];
    float thr = act[car * 2 + 1];
    int hs = ev_s_head[car], ts = ev_s_tail[car], ht = ev_t_head[car], tt = ev_t_tail[car];
    int tr = car_track[car];
    int off = g_off[tr], H = g_h[tr], W = g_w[tr];
    float ox = g_ox[tr], oy = g_oy[tr], res = g_res[tr];
    float col = 0.0f, o_sf = 0.0f, o_sr = 0.0f, o_beta = 0.0f;
    float nsf1 = 0.0f, nsr1 = 0.0f, nsf2 = 0.0f, nsr2 = 0.0f;
    int m1 = n1[car];
    int ntot = m1 + n2[car];
    int kk = 0;
    int seg = 0;
    int snapped = 0;
    for (int j = 0; j < ntot; ++j) {
        if (j == m1) {
            snap[car * 4 + 0] = x - lr * PCOS(psi);
            snap[car * 4 + 1] = y - lr * PSIN(psi);
            snap[car * 4 + 2] = psi;
            snap[car * 4 + 3] = vx;
            snapped = 1;
            seg = 1;
            kk = 0;
        }
        while (hs < ts && k >= ev_s_k[car * EVS + hs % EVS]) { c_steer = ev_s_v[car * EVS + hs % EVS]; hs += 1; }
        while (ht < tt && k >= ev_t_k[car * EVS + ht % EVS]) { thr = ev_t_v[car * EVS + ht % EVS]; ht += 1; }
        float nsf = 0.0f, nsr = 0.0f;
        if (model == 0) {
            steer = autodrive_steer(steer, c_steer, rate_deg, limit_deg);
            float wheel = -steer * DEG2RAD;
            float vxp = max(vx, 0.0f);
            float a_req = 0.0f;
            if (thr <= 0.0f) {
                if (vxp > 0.05f) a_req = -mu * a_brake;
                else a_req = -vxp / 0.01f;
            } else {
                a_req = k_servo * (v_per_thr * thr - vxp);
                a_req = min(mu * a_drive, max(-mu * a_eb, a_req));
            }
            float nf = max(0.05f * m * G, m * (G * lr - ax * hcg) / L);
            float nr = max(0.05f * m * G, m * (G * lf + ax * hcg) / L);
            float fx = m * a_req;
            float fxf = fx * nf / (nf + nr);
            float fxr = fx - fxf;
            float vxs = max(vxp, 0.1f);
            float w_eff = PATAN(k_us * PTAN(wheel));
            float af = w_eff - PATAN2(vy + lf * r, vxs);
            float ar = -PATAN2(vy - lr * r, vxs);
            float gf = front_grip(wheel, g_lo, d1, d2);
            float uf = min(1.0f, fabs(fxf) / max(1e-6f, mu * xpeak * nf));
            float ur = min(1.0f, fabs(fxr) / max(1e-6f, mu * xpeak * nr));
            float cfc = PSQRT(max(0.0f, 1.0f - k_couple * uf * uf));
            float crc = PSQRT(max(0.0f, 1.0f - k_couple * ur * ur));
            float ext_f = ext_v * gf * front_peak;
            float fyf = sgn(af) * mu * sy * nf * curve(fabs(af), ext_s, ext_f, asy_s, min(asy_v, ext_f)) * cfc;
            float fyr = sgn(ar) * mu * sy * rear_grip * nr * curve(fabs(ar), ext_s, ext_v, asy_s, asy_v) * crc;
            float cw = PCOS(wheel);
            float sw = PSIN(wheel);
            float fx_b = fxf * cw - fyf * sw + fxr;
            float fy_b = fxf * sw + fyf * cw + fyr;
            float mz = lf * (fxf * sw + fyf * cw) - lr * fyr;
            float dvx = fx_b / m + vy * r - drag * vxp;
            float dvy = fy_b / m - vxp * r - drag * vy;
            float dr = mz / iz - ang_drag * r;
            float vxn = max(0.0f, vx + DT * dvx);
            float vyn = vy + DT * dvy;
            float rn = r + DT * dr;
            float wb = min(1.0f, max(0.0f, vxn - 1.0f));
            if (wb < 1.0f) {
                float r_k = vxn * PTAN(PATAN(k_us * PTAN(wheel))) / L;
                rn = wb * rn + (1.0f - wb) * r_k;
                vyn = wb * vyn + (1.0f - wb) * lr * r_k;
            }
            ax = dvx;
            vx = vxn;
            vy = vyn;
            r = rn;
            float sf = fabs(af) / ext_s;
            float sr = fabs(ar) / ext_s;
            if (vx > 1.0f) {
                o_sf = max(o_sf, sf);
                o_sr = max(o_sr, sr);
                float beta_kin = PATAN(lr / L * k_us * PTAN(wheel));
                float beta = fabs(PATAN2(vy, vx) - beta_kin);
                o_beta = max(o_beta, beta);
                if (sf > SLIDE_SLIP) nsf = 1.0f;
                if (sr > SLIDE_SLIP) nsr = 1.0f;
            }
        } else {
            float target = c_steer * max_steer;
            float wheel = -steer * DEG2RAD;
            float stp = steer_rate * DT;
            wheel = wheel + min(stp, max(-stp, target - wheel));
            steer = -wheel * RAD2DEG;
            float v = vx;
            float steer_eff = wheel;
            if (v >= 0.5f) {
                float aw = fabs(wheel);
                float dem = v * v * PTAN(aw) / WHEELBASE;
                if (slide > 0.5f) {
                    if (dem < e_a_slide) slide = 0.0f;
                } else {
                    float lim = 0.0f;
                    if (aw <= e_d1) lim = e_a_hi;
                    else if (aw >= e_d2) lim = e_a_lo;
                    else lim = e_a_hi + (e_a_lo - e_a_hi) * (aw - e_d1) / (e_d2 - e_d1);
                    if (dem > lim) over = over + 1.0f;
                    else over = 0.0f;
                    if (over >= over_steps) { slide = 1.0f; over = 0.0f; }
                }
                if (slide > 0.5f && dem > e_a_slide) steer_eff = sgn(wheel) * PATAN(e_a_slide * WHEELBASE / (v * v));
                else steer_eff = sgn(wheel) * PATAN(k_us * PTAN(aw));
            } else {
                slide = 0.0f;
            }
            float acc = 0.0f;
            if (thr > 0.0f) {
                acc = max(-(e_coast + E_SLOW_DRAG * v), min(e_a_up, e_k_speed * (e_v_per_thr * thr - v)));
            } else {
                if (v > 0.05f) acc = -(e_coast_zero + E_SLOW_DRAG * v);
                else acc = -v / 0.01f;
            }
            if (v > 0.5f) acc = acc - e_turn_drag * fabs(wheel);
            v = max(0.0f, v + DT * acc);
            float rr = v * PTAN(steer_eff) / WHEELBASE;
            vx = v;
            vy = lr * rr;
            r = rr;
            ax = acc;
            if (slide > 0.5f) { nsf = 1.0f; o_sf = max(o_sf, 3.0f); }
        }
        if (seg == 0) { nsf1 += nsf; nsr1 += nsr; }
        else { nsf2 += nsf; nsr2 += nsr; }
        float c = PCOS(psi);
        float s = PSIN(psi);
        float dx = DT * (vx * c - vy * s);
        float dy = DT * (vx * s + vy * c);
        float dpsi = DT * r;
        if (kahan != 0) {
            float2 a = kahan_add(x, cx, dx); x = a.x; cx = a.y;
            a = kahan_add(y, cy, dy); y = a.x; cy = a.y;
            a = kahan_add(psi, cpsi, dpsi); psi = a.x; cpsi = a.y;
        } else {
            x = x + dx;
            y = y + dy;
            psi = psi + dpsi;
        }
        k += 1;
        kk += 1;
        if (check_walls != 0 && kk % COLLISION_EVERY == 0) {
            if (wall_hit(x, y, psi, wall, off, H, W, ox, oy, res) != 0) { col = 1.0f; break; }
        }
    }
    if (snapped == 0) {
        snap[car * 4 + 0] = x - lr * PCOS(psi);
        snap[car * 4 + 1] = y - lr * PSIN(psi);
        snap[car * 4 + 2] = psi;
        snap[car * 4 + 3] = vx;
    }
    S[0] = x; S[1] = y; S[2] = psi; S[3] = vx; S[4] = vy; S[5] = r; S[6] = steer; S[7] = ax; S[8] = slide;
    S[9] = over; S[10] = cx; S[11] = cy; S[12] = cpsi;
    kabs[car] = k;
    act[car * 2 + 0] = c_steer;
    act[car * 2 + 1] = thr;
    ev_s_head[car] = hs;
    ev_t_head[car] = ht;
    device float* O = out + car * NOUT;
    O[0] = col; O[1] = o_sf; O[2] = o_sr; O[3] = o_beta; O[4] = nsf1; O[5] = nsr1; O[6] = nsf2; O[7] = nsr2;
}

// ---- LiDAR ----------------------------------------------------------------------------------------
inline float dt_at(float x, float y, device const float* dt, int off, int H, int W, float ox, float oy, float res) {
    float xt = x - ox;
    float yt = y - oy;
    if (xt < 0.0f || xt >= float(W) * res || yt < 0.0f || yt >= float(H) * res) return dt[off + H * W - 1];
    return dt[off + int(yt / res) * W + int(xt / res)];
}

kernel void lidar_scan(device const float* pose [[buffer(0)]], device const int* car_track [[buffer(1)]],
                       device const float* dt [[buffer(2)]], device const int* g_off [[buffer(3)]],
                       device const int* g_h [[buffer(4)]], device const int* g_w [[buffer(5)]],
                       device const float* g_ox [[buffer(6)]], device const float* g_oy [[buffer(7)]],
                       device const float* g_res [[buffer(8)]], device const float* sines [[buffer(9)]],
                       device const float* cosines [[buffer(10)]],
                       constant float& amin_hi [[buffer(11)]], constant float& amin_lo [[buffer(12)]],
                       constant float& inc_hi [[buffer(13)]], constant float& inc_lo [[buffer(14)]],
                       constant float& kdis_hi [[buffer(15)]], constant float& kdis_lo [[buffer(16)]],
                       constant float& eps [[buffer(17)]], constant float& max_range [[buffer(18)]],
                       constant int& n_beams [[buffer(19)]], constant int& theta_dis [[buffer(20)]],
                       constant int& max_iter [[buffer(21)]], constant int& total_n [[buffer(22)]],
                       device float* ranges [[buffer(23)]], device int* iters [[buffer(24)]],
                       uint tid [[thread_position_in_grid]]) {
    if (int(tid) >= total_n) return;
    int car = int(tid) / n_beams;
    int b = int(tid) - car * n_beams;
    int tr = car_track[car];
    int off = g_off[tr], H = g_h[tr], W = g_w[tr];
    float ox = g_ox[tr], oy = g_oy[tr], res = g_res[tr];
    float dis = float(theta_dis);
    // ti = theta_dis * (yaw + angle_min) / (2 pi), in double-float
    float2 ti = df_mul(df_add(float2(pose[car * 3 + 2], 0.0f), float2(amin_hi, amin_lo)), float2(kdis_hi, kdis_lo));
    float q = trunc(ti.x / dis);                           // np.fmod, then into [0, dis)
    ti = df_add(ti, float2(-q * dis, 0.0f));
    while (df_lt0(ti)) ti = df_add(ti, float2(dis, 0.0f));
    while (df_ge(ti, dis)) ti = df_add(ti, float2(-dis, 0.0f));
    ti = df_add(ti, df_mul(float2(float(b), 0.0f), float2(inc_hi, inc_lo)));
    while (df_ge(ti, dis)) ti = df_add(ti, float2(-dis, 0.0f));
    int idx = df_floor(ti);
    idx = clamp(idx, 0, theta_dis - 1);
    float s = sines[idx];
    float c = cosines[idx];
    float x = pose[car * 3 + 0];
    float y = pose[car * 3 + 1];
    float d = dt_at(x, y, dt, off, H, W, ox, oy, res);
    float total = d;
    int n = 0;
    while (d > eps && total <= max_range && n < max_iter) {
        x = x + d * c;
        y = y + d * s;
        d = dt_at(x, y, dt, off, H, W, ox, oy, res);
        total = total + d;
        n += 1;
    }
    if (total > max_range) total = max_range;
    ranges[car * n_beams + b] = clamp(total, 0.0f, max_range);
    iters[car * n_beams + b] = n;
}

// ---- pooling with the sensor model ----------------------------------------------------------------
inline uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
inline float u01(thread uint& s) { s = pcg_hash(s); return (float(s >> 8) + 0.5f) * (1.0f / 16777216.0f); }

kernel void pool_scan(device const float* ranges [[buffer(0)]], device const float* noise [[buffer(1)]],
                      device const float* dropout [[buffer(2)]], constant int& n_beams [[buffer(3)]],
                      constant int& n_bins [[buffer(4)]], constant int& seed [[buffer(5)]],
                      constant int& total_n [[buffer(6)]], constant float& max_range [[buffer(7)]],
                      device float* mean_out [[buffer(8)]], device float* min_out [[buffer(9)]],
                      uint tid [[thread_position_in_grid]]) {
    if (int(tid) >= total_n) return;
    int car = int(tid) / n_bins;
    int j = int(tid) - car * n_bins;
    int base = n_beams / n_bins;
    int extra = n_beams - base * n_bins;
    int start = j * base + min(j, extra);
    int cnt = j < extra ? base + 1 : base;
    float sd = noise[car];
    float pd = dropout[car];
    float acc = 0.0f;
    float lo = max_range;
    for (int i = 0; i < cnt; ++i) {
        int b = start + i;
        float v = ranges[car * n_beams + b];
        if (sd > 0.0f || pd > 0.0f) {
            uint s = pcg_hash(uint(seed) ^ pcg_hash(uint(car * n_beams + b) * 2654435761u + 0x9e3779b9u));
            if (sd > 0.0f) {
                float u1 = u01(s), u2 = u01(s);
                v = v + sd * PSQRT(-2.0f * precise::log(u1)) * PCOS(6.283185307179586f * u2);
            }
            if (pd > 0.0f) {
                if (u01(s) < pd) v = max_range;
            }
        }
        if (isnan(v)) v = max_range;
        v = clamp(v, 0.0f, max_range);
        acc += v;
        lo = min(lo, v);
    }
    mean_out[car * n_bins + j] = acc / float(cnt) / max_range;
    min_out[car * n_bins + j] = lo / max_range;
}

// ---- trap labels (run17) --------------------------------------------------------------------------
kernel void trap_dirs(device const float* pose [[buffer(0)]], device const int* car_track [[buffer(1)]],
                      device const float* ranges [[buffer(2)]], device const uchar* trap [[buffer(3)]],
                      device const int* g_off [[buffer(4)]], device const int* g_h [[buffer(5)]],
                      device const int* g_w [[buffer(6)]], device const float* g_ox [[buffer(7)]],
                      device const float* g_oy [[buffer(8)]], device const float* g_res [[buffer(9)]],
                      device const uchar* has_trap [[buffer(10)]], device const int* bin_mid [[buffer(11)]],
                      device const float* bin_ang [[buffer(12)]], device const float* rays_hi [[buffer(13)]],
                      device const float* rays_lo [[buffer(14)]], constant int& n_bins [[buffer(15)]],
                      constant int& n_beams [[buffer(16)]], constant int& n_rays [[buffer(17)]],
                      constant int& total_n [[buffer(18)]], device uchar* out [[buffer(19)]],
                      uint tid [[thread_position_in_grid]]) {
    if (int(tid) >= total_n) return;
    int car = int(tid) / n_bins;
    int j = int(tid) - car * n_bins;
    int tr = car_track[car];
    uchar hit = 0;
    if (has_trap[tr] != 0) {
        int off = g_off[tr], H = g_h[tr], W = g_w[tr];
        float ox = g_ox[tr], oy = g_oy[tr], res = g_res[tr];
        float a = pose[car * 3 + 2] + bin_ang[j];
        float ca = PCOS(a);
        float sa = PSIN(a);
        float reach = ranges[car * n_beams + bin_mid[j]];
        float lx = pose[car * 3 + 0];
        float ly = pose[car * 3 + 1];
        for (int i = 0; i < n_rays; ++i) {
            float d = rays_hi[i];
            if (d > reach || (d == reach && rays_lo[i] >= 0.0f)) break;
            float px = lx + ca * d;
            float py = ly + sa * d;
            int r = int((py - oy) / res);
            int c = int((px - ox) / res);
            if (r >= 0 && c >= 0 && r < H && c < W) {
                if (trap[off + r * W + c] != 0) { hit = 1; break; }
            }
        }
    }
    out[car * n_bins + j] = hit;
}

// ---- nearest point on a polyline (GpuBank.project, the teacher's line search) ----------------------
// guess[car] < 0: the whole line (first minimum wins, as np.argmin); else the window guess-w .. guess+w (mod count),
// in that order. With use_lo, the points' float32 rounding errors are added to (point - car) first.
kernel void nearest(device const int* car_track [[buffer(0)]], device const float* x [[buffer(1)]],
                    device const float* y [[buffer(2)]], device const int* guess [[buffer(3)]],
                    device const float* px [[buffer(4)]], device const float* py [[buffer(5)]],
                    device const float* px_lo [[buffer(6)]], device const float* py_lo [[buffer(7)]],
                    device const int* count [[buffer(8)]], constant int& stride [[buffer(9)]],
                    constant int& window [[buffer(10)]], constant int& use_lo [[buffer(11)]],
                    constant int& n_cars [[buffer(12)]], device int* out [[buffer(13)]],
                    uint tid [[thread_position_in_grid]]) {
    int car = int(tid);
    if (car >= n_cars) return;
    int tr = car_track[car];
    int n = count[tr];
    int base = tr * stride;
    float cxx = x[car], cyy = y[car];
    int g = guess[car];
    int best = 0;
    float bd = INFINITY;
    int m = g < 0 ? n : 2 * window + 1;
    for (int o = 0; o < m; ++o) {
        int i = g < 0 ? o : (((g - window + o) % n) + n) % n;
        float dx = px[base + i] - cxx;
        float dy = py[base + i] - cyy;
        if (use_lo != 0) { dx = dx + px_lo[base + i]; dy = dy + py_lo[base + i]; }
        float d2 = dx * dx + dy * dy;
        if (d2 < bd) { bd = d2; best = i; }
    }
    out[car] = best;
}

// ---- self-checks ----------------------------------------------------------------------------------
kernel void selfcheck(device float* out [[buffer(0)]], constant float& inc [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float s = 1000.0f, c = 0.0f, p = 1000.0f;
    for (int k = 0; k < 100000; ++k) { float2 a = kahan_add(s, c, inc); s = a.x; c = a.y; p = p + inc; }
    float z = inc * 0.0f;
    out[0] = s;
    out[1] = p;
    out[2] = isnan(z / z) ? 1.0f : 0.0f;
}
'''
for _k, _v in dict(EVS=EV_SLOTS, NSG=NSG, NPG=NPG, NOUT=NOUT).items():
    SRC = SRC.replace(f'@{_k}@', str(_v))

_LIB = None


def lib():
    """The compiled Metal library (compiled once per process)."""
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(SRC)
    return _LIB


def selfcheck() -> dict:
    """Kahan summation and isnan on this Metal compiler (both break under fast math)."""
    out = torch.zeros(3, device='mps')
    lib().selfcheck(out, 0.00025, threads=1)
    s, p, nan = out.cpu().tolist()
    return dict(kahan_sum=s, plain_sum=p, exact=1000 + 100000 * 0.00025, kahan_ok=abs(s - 1025.0) < 1e-3,
                isnan_ok=nan == 1.0)


def df_split(a):
    """float64 values -> (hi, lo) float32 numpy arrays with hi + lo = a to about 48 bits."""
    import numpy as np
    a = np.asarray(a, np.float64)
    hi = a.astype(np.float32)
    lo = (a - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


def df_const(v: float):
    hi, lo = df_split(v)
    return float(hi), float(lo)
