#include "psp_room.h"
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

enum { lines = 16, slots = 4, max_image_taps = 14 };
/* Image-source tap: 4-point cubic Lagrange fractional delay around `delay` (nodes at delay - 1 .. delay + 2)
 * with the path gain folded into the weights. */
typedef struct { int delay; double w[4]; } ImageTap;
typedef struct {
    bool enabled;
    int count, microphones;
    bool reflections;
    uint8_t tap_count[PSP_ROOM_MAX_RECEIVERS][PSP_ROOM_MAX_EMITTERS];
    ImageTap image[PSP_ROOM_MAX_RECEIVERS][PSP_ROOM_MAX_EMITTERS][max_image_taps];
    _Alignas(32) double diffuse[PSP_ROOM_MAX_RECEIVERS][lines];
    _Alignas(32) double loop[lines];
    _Alignas(32) double lp[lines];
    double pole;
    int length[lines], position[lines], max_length;
    int inject_delay[PSP_ROOM_MAX_EMITTERS][lines];
    _Alignas(32) double inject_gain[PSP_ROOM_MAX_EMITTERS][lines];
    float *history;
    int cursor, valid;
} Response;

struct PSPRoom {
    double rate;
    int count;
    bool started;
    // Solver queue only. A lid-only update must not restart the room tail.
    PSPRoomParams settings;
    PSPRoomGeometry spatial;
    int capacity, fade, remaining, current, previous;
    Response state[slots];
    _Atomic bool busy[slots];
    _Atomic int pending;
};

void psp_room_destroy(PSPRoom *room) {
    if (!room) return;
    for (int i = 0; i < slots; ++i) free(room->state[i].history);
    free(room);
}

PSPRoom *psp_room_create(double rate, int32_t count) {
    if (!isfinite(rate) || rate < 8000 || rate > 768000 || count < 1 || count > PSP_ROOM_MAX_EMITTERS) return NULL;
    PSPRoom *room = NULL;
    if (posix_memalign((void **)&room, 32, sizeof *room) != 0 || !room) return NULL;
    memset(room, 0, sizeof *room);
    room->rate = rate;
    room->count = count;
    // +4: the cubic image taps read up to delay + 2 while keeping the 0.30 s delay range.
    room->capacity = (int)ceil(rate * 0.30) + 4;
    room->fade = (int)ceil(rate * 0.12);
    atomic_init(&room->pending, -1);
    for (int i = 0; i < slots; ++i) {
        atomic_init(&room->busy[i], i == 0);
        room->state[i].history = calloc(room->capacity * (lines + count), sizeof(float));
        if (!room->state[i].history) { psp_room_destroy(room); return NULL; }
    }
    return room;
}

static void clear_tail(Response *r) {
    r->valid = r->cursor = 0;
    memset(r->lp, 0, sizeof r->lp);
    memset(r->position, 0, sizeof r->position);
}

void psp_room_reset(PSPRoom *room) {
    if (!room) return;
    clear_tail(&room->state[room->current]);
    if (room->remaining) atomic_store(&room->busy[room->previous], false);
    room->remaining = 0;
}

static inline simd_double3 load3(const double a[3]) {
    return (simd_double3){a[0], a[1], a[2]};
}

static inline double pattern3(simd_double3 axis, simd_double3 ray, double amount) {
    const double denom = simd_length_squared(axis) * simd_length_squared(ray);
    if (denom < 1.0e-20) return 1.0;
    const double cos_th = simd_clamp(simd_dot(axis, ray) / sqrt(denom), -1.0, 1.0);
    return 1.0 - 0.5 * simd_clamp(amount, 0.0, 1.0) * (1.0 - cos_th);
}

static inline double wall_alpha(int face, double a, double b, double c) {
    switch (face) {
    case 4:  return b;
    case 5:  return c;
    default: return a;
    }
}

static bool finite3(const double a[3]) {
    return isfinite(a[0]) && isfinite(a[1]) && isfinite(a[2]);
}

static inline double smoothstep_d(double edge0, double edge1, double x) {
    const double t = simd_clamp((x - edge0) / fmax(1.0e-9, edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

typedef struct {
    bool enabled;
    int32_t axis;
    bool has_custom_planform;
    double wx, ly, edge;
    double x0_box, y0_box;
    double z_rim, rim_depth;
    double open_gate, refl_open, tau_panel;
    double span_lo[PSP_ROOM_SCREEN_NY];
    double span_hi[PSP_ROOM_SCREEN_NY];
    simd_double3 p0, tx, ty, n; // +n = outer shadow face, -n = inner reflective face
    simd_double3 slat_n;        // Individual slat normal for axis == 3 (Venetian-swell louvers)
} Screen3D;

static bool validate_screen(const PSPRoomScreen *s) {
    if (!s->enabled) return true;
    if (!isfinite(s->width_x_m) || !isfinite(s->length_y_m) ||
        !isfinite(s->hinge_x_m) || !isfinite(s->hinge_y_m) ||
        !isfinite(s->hinge_z_m) || !isfinite(s->origin_y_m) ||
        !isfinite(s->open_angle_deg) || !isfinite(s->reflectivity) ||
        !isfinite(s->case_rim_depth_m)) {
        return false;
    }
    if (s->has_custom_planform) {
        for (int i = 0; i < PSP_ROOM_SCREEN_NY; ++i) {
            if (!isfinite(s->row_span_lo[i]) || !isfinite(s->row_span_hi[i])) return false;
        }
    }
    return true;
}

static Screen3D build_screen3d(const PSPRoomScreen *s) {
    Screen3D out = {0};
    if (!s->enabled) return out;
    out.enabled = true;
    out.axis = s->hinge_axis;
    out.has_custom_planform = (s->has_custom_planform != 0);
    out.wx = fmax(0.05, s->width_x_m);
    out.ly = fmax(0.05, s->length_y_m);
    out.edge = fmin(0.04, 0.20 * fmin(out.wx, out.ly));
    out.x0_box = s->hinge_x_m;
    out.y0_box = (s->hinge_axis == 1) ? (s->hinge_y_m - out.ly) : s->origin_y_m;
    out.z_rim = s->hinge_z_m;
    out.rim_depth = (s->hinge_axis == 2 || s->hinge_axis == 3) ? 0.0 : fmax(0.0, s->case_rim_depth_m);

    const double angle_deg = simd_clamp(s->open_angle_deg, 0.0, 88.0);
    const double eff_deg = (s->hinge_axis == 3)
        ? simd_clamp(angle_deg * 1.75, 0.8, 84.0)
        : fmax(0.8, angle_deg);
    double sin_t = 0.0, cos_t = 1.0;
    sincospi(eff_deg / 180.0, &sin_t, &cos_t);

    const double refl = simd_clamp(s->reflectivity, 0.0, 1.2);
    out.open_gate = smoothstep_d(2.0, 9.0, angle_deg);
    out.refl_open = refl * out.open_gate;
    // Pressure transmission past the blocking wooden lid (1.0 when reflectivity == 0).
    out.tau_panel = 1.0 - 0.82 * simd_clamp(s->reflectivity, 0.0, 1.0);

    if (out.axis == 1) {
        out.p0 = (simd_double3){s->hinge_x_m, s->hinge_y_m, s->hinge_z_m};
        out.tx = (simd_double3){1.0, 0.0, 0.0};
        out.ty = (simd_double3){0.0, -cos_t, sin_t};
        out.n  = (simd_double3){0.0, sin_t, cos_t};
        out.slat_n = out.n;
    } else if (out.axis == 2) {
        out.p0 = (simd_double3){s->hinge_x_m, s->hinge_y_m, s->hinge_z_m};
        out.tx = (simd_double3){ cos_t, -sin_t, 0.0};
        out.ty = (simd_double3){ 0.0,    0.0,   1.0};
        out.n  = (simd_double3){-sin_t, -cos_t, 0.0};
        out.slat_n = out.n;
    } else if (out.axis == 3) {
        // Stationary vertical Giraffe frame at y = hinge_y_m filled with horizontal Venetian-swell slats.
        out.p0 = (simd_double3){s->hinge_x_m, s->hinge_y_m, s->hinge_z_m};
        out.tx = (simd_double3){1.0,  0.0, 0.0};
        out.ty = (simd_double3){0.0,  0.0, 1.0};
        out.n  = (simd_double3){0.0, -1.0, 0.0};
        out.slat_n = (simd_double3){0.0, -cos_t, -sin_t};
    } else {
        out.p0 = (simd_double3){s->hinge_x_m, s->origin_y_m, s->hinge_z_m};
        out.tx = (simd_double3){cos_t, 0.0, sin_t};
        out.ty = (simd_double3){0.0, 1.0, 0.0};
        out.n  = (simd_double3){-sin_t, 0.0, cos_t};
        out.slat_n = out.n;
    }
    for (int i = 0; i < PSP_ROOM_SCREEN_NY; ++i) {
        const double lo = out.has_custom_planform ? simd_clamp(s->row_span_lo[i], 0.0, 0.92) : 0.0;
        const double hi = out.has_custom_planform ? simd_clamp(s->row_span_hi[i], lo + 0.08, 1.0) : 1.0;
        out.span_lo[i] = lo * out.wx;
        out.span_hi[i] = hi * out.wx;
    }
    return out;
}

static inline double screen_footprint(const Screen3D *s, double u, double v) {
    const double e = s->edge;
    const double wv = smoothstep_d(-e, e, v) * smoothstep_d(-e, e, s->ly - v);
    if (wv <= 0.0) return 0.0;
    double x_lo = 0.0, x_hi = s->wx;
    if (s->has_custom_planform) {
        const double pos = simd_clamp((v / s->ly) * (double)PSP_ROOM_SCREEN_NY - 0.5,
                                      0.0, (double)(PSP_ROOM_SCREEN_NY - 1));
        const int i0 = (int)floor(pos);
        const int i1 = (i0 + 1 < PSP_ROOM_SCREEN_NY) ? (i0 + 1) : i0;
        const double f = pos - (double)i0;
        x_lo = simd_mix(s->span_lo[i0], s->span_lo[i1], f);
        x_hi = simd_mix(s->span_hi[i0], s->span_hi[i1], f);
    }
    const double wu = smoothstep_d(-e, e, u - x_lo) * smoothstep_d(-e, e, x_hi - u);
    return wu * wv;
}

static inline double louver_closure(const Screen3D *s, simd_double3 ray_vec) {
    if (s->axis != 3) return 1.0;
    const double ay = fabs(ray_vec.y);
    if (ay <= 1.0e-9) return 1.0;
    return simd_clamp(fabs(simd_dot(ray_vec, s->slat_n)) / fmax(0.12 * simd_length(ray_vec), ay), 0.0, 1.0);
}

static inline double screen_lid_transmission(const Screen3D *s, simd_double3 a, simd_double3 b) {
    if (!s->enabled) return 1.0;
    const simd_double3 ab = b - a;
    const double denom = simd_dot(ab, s->n);
    if (fabs(denom) <= 1.0e-9) return 1.0;
    const double t = simd_dot(s->p0 - a, s->n) / denom;
    if (!(t > 1.0e-4 && t < 1.0 - 1.0e-4)) return 1.0;
    const simd_double3 rel = a + t * ab - s->p0;
    const double w = screen_footprint(s, simd_dot(rel, s->tx), simd_dot(rel, s->ty)) * louver_closure(s, ab);
    return 1.0 - w * (1.0 - s->tau_panel);
}

static inline double screen_belly_transmission(const Screen3D *s, simd_double3 a, simd_double3 b) {
    if (!s->enabled || s->rim_depth <= 0.005) return 1.0;
    const double z_belly = s->z_rim - s->rim_depth;
    const double dz = b.z - a.z;
    if (fabs(dz) <= 1.0e-9) return 1.0;
    const double t = (z_belly - a.z) / dz;
    // Endpoints on the soundboard itself sit at t ~ 0 or t ~ 1; only rays piercing across the body are shaded.
    if (!(t > 0.02 && t < 0.98)) return 1.0;
    const simd_double3 p_hit = a + t * (b - a);
    const double w = screen_footprint(s, p_hit.x - s->x0_box, p_hit.y - s->y0_box);
    return 1.0 - 0.78 * w;
}
static inline double screen_rim_transmission(const Screen3D *s, simd_double3 a, simd_double3 b) {
    if (!s->enabled || s->rim_depth <= 0.005) return 1.0;
    if (!(a.z <= s->z_rim - 0.005 && a.z >= s->z_rim - s->rim_depth - 0.05)) return 1.0;
    const simd_double3 ab = b - a;
    const double len = fmax(1.0e-6, simd_length(ab));
    const double dz_dir = ab.z / len;
    if (dz_dir <= -0.12) return 1.0; // Open underside below horizontal soundboard
    if (ab.z > 1.0e-4) {
        const double t_top = (s->z_rim - a.z) / ab.z;
        if (t_top > 0.0 && t_top <= 1.0) {
            const simd_double3 p_top = a + t_top * ab;
            const double w_ap = screen_footprint(s, p_top.x - s->x0_box, p_top.y - s->y0_box);
            return 0.48 + 0.52 * w_ap;
        }
        return 0.48;
    }
    return 0.48 + 0.52 * smoothstep_d(0.0, 0.12, -dz_dir);
}

static inline double ray_wall_hit(simd_double3 pos, simd_double3 dir, const double surfaces[6],
                                  double fallback_d, int *out_face) {
    double t_best = 1.0e9;
    int hit = 0;
    const double p_arr[3] = {pos.x, pos.y, pos.z};
    const double u_arr[3] = {dir.x, dir.y, dir.z};
    for (int j = 0; j < 3; ++j) {
        if (fabs(u_arr[j]) > 1.0e-9) {
            const int face = (u_arr[j] > 0.0) ? (2 * j + 1) : (2 * j);
            const double tj = (surfaces[face] - p_arr[j]) / u_arr[j];
            if (tj > 0.05 && tj < t_best) {
                t_best = tj;
                hit = face;
            }
        }
    }
    *out_face = hit;
    return (t_best < 1.0e8) ? t_best : fallback_d;
}

static inline void append_image_tap(Response *r, int ch, int z, int max_delay, double samples, double gain) {
    if (!(fabs(gain) > 1.0e-9)) return;
    const int idx = r->tap_count[ch][z];
    if (idx >= max_image_taps) return;
    const double clamped = simd_clamp(samples, 1.0, (double)max_delay);
    const double s_floor = floor(clamped);
    const double u = clamped - s_floor;
    // Lagrange basis at nodes -1, 0, 1, 2 for a delay of s_floor + u: flat to -1.07 dB
    // at fs/4 (linear interpolation: -3.01 dB), unity and exact at u = 0.
    r->image[ch][z][idx] = (ImageTap){(int)s_floor, {
        gain * (-u * (u - 1.0) * (u - 2.0) / 6.0),
        gain * ((u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0),
        gain * (-(u + 1.0) * u * (u - 2.0) / 2.0),
        gain * ((u + 1.0) * u * (u - 1.0) / 6.0)}};
    r->tap_count[ch][z] = (uint8_t)(idx + 1);
}

static bool is_prime_delay(int n) {
    if (n < 2) return false;
    if ((n & 1) == 0) return n == 2;
    for (int d = 3; d * d <= n; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

static int select_coprime_prime_delay(int target, int lo, int hi, const int *used, int used_count) {
    int base = target < lo ? lo : (target > hi ? hi : target);
    if ((base & 1) == 0) base++;
    int span = hi - lo;
    for (int delta = 0; delta <= span; delta += 2) {
        for (int s = -1; s <= 1; s += 2) {
            int cand = base + s * delta;
            if (cand < lo || cand > hi || !is_prime_delay(cand)) continue;
            bool taken = false;
            for (int i = 0; i < used_count; ++i) {
                if (used[i] == cand) { taken = true; break; }
            }
            if (!taken) return cand;
        }
    }
    return base | 1;
}

// 16x16 orthogonal Fast Walsh-Hadamard transform composed with a signed coprime
// stride-3 permutation: Q^T Q = I_16 with |Q_ij| = 1/4 across all 16 delay lines,
// scattering both monopole and zero-sum dipole zone vectors without 2-cycle ringing.
static inline void mix_hadamard16(const double x[lines], double y[lines]) {
    const double a0 = x[0] + x[1],   a1 = x[0] - x[1],   a2 = x[2] + x[3],   a3 = x[2] - x[3];
    const double a4 = x[4] + x[5],   a5 = x[4] - x[5],   a6 = x[6] + x[7],   a7 = x[6] - x[7];
    const double a8 = x[8] + x[9],   a9 = x[8] - x[9],   a10= x[10]+ x[11],  a11= x[10]- x[11];
    const double a12= x[12]+ x[13],  a13= x[12]- x[13],  a14= x[14]+ x[15],  a15= x[14]- x[15];

    const double b0 = a0 + a2,   b1 = a1 + a3,   b2 = a0 - a2,   b3 = a1 - a3;
    const double b4 = a4 + a6,   b5 = a5 + a7,   b6 = a4 - a6,   b7 = a5 - a7;
    const double b8 = a8 + a10,  b9 = a9 + a11,  b10= a8 - a10,  b11= a9 - a11;
    const double b12= a12+ a14,  b13= a13+ a15,  b14= a12- a14,  b15= a13- a15;

    const double c0 = b0 + b4,   c1 = b1 + b5,   c2 = b2 + b6,   c3 = b3 + b7;
    const double c4 = b0 - b4,   c5 = b1 - b5,   c6 = b2 - b6,   c7 = b3 - b7;
    const double c8 = b8 + b12,  c9 = b9 + b13,  c10= b10+ b14,  c11= b11+ b15;
    const double c12= b8 - b12,  c13= b9 - b13,  c14= b10- b14,  c15= b11- b15;

    y[0]  =  0.25 * (c0 + c8);
    y[1]  = -0.25 * (c3 + c11);
    y[2]  =  0.25 * (c6 + c14);
    y[3]  = -0.25 * (c1 - c9);
    y[4]  = -0.25 * (c4 - c12);
    y[5]  =  0.25 * (c7 - c15);
    y[6]  =  0.25 * (c2 + c10);
    y[7]  = -0.25 * (c5 + c13);
    y[8]  = -0.25 * (c0 - c8);
    y[9]  = -0.25 * (c3 - c11);
    y[10] =  0.25 * (c6 - c14);
    y[11] =  0.25 * (c1 + c9);
    y[12] = -0.25 * (c4 + c12);
    y[13] =  0.25 * (c7 + c15);
    y[14] = -0.25 * (c2 - c10);
    y[15] =  0.25 * (c5 - c13);
}

// 16 quasi-uniform Fibonacci-sphere unit ray directions for physical wave-coherent FDN injection.
static const double kRayDirs[lines][3] = {
    { 0.245145,  0.000000,  0.969486}, {-0.388679,  0.349013,  0.852999},
    { 0.068049, -0.681519,  0.728636}, { 0.451751,  0.692978,  0.562155},
    {-0.855952, -0.219412,  0.468193}, { 0.848292, -0.371190,  0.377437},
    {-0.413917,  0.869128,  0.270718}, {-0.207807, -0.966039,  0.153602},
    { 0.779832,  0.625113,  0.031250}, {-0.992440,  0.062857, -0.105131},
    { 0.674615, -0.701081, -0.230998}, {-0.072579,  0.933349, -0.351556},
    {-0.556702, -0.696191, -0.453212}, { 0.808764,  0.171485, -0.562578},
    {-0.630555,  0.340147, -0.697639}, { 0.219967, -0.452580, -0.864168}
};

// Six first-order image sources per emitter, plus an optional direct path.
// A serial producer can replace pending work while transport is stopped.
bool psp_room_prepare(PSPRoom *room, const PSPRoomParams *p, const PSPRoomGeometry *sp) {
    if (!room || !sp || !p || sp->num_mics < 1 || sp->num_mics > PSP_ROOM_MAX_RECEIVERS ||
        !finite3(sp->floor_center) || !isfinite(sp->advance_seconds) ||
        !(sp->air_density_kg_m3 > 0 && sp->air_density_kg_m3 < 10) ||
        !isfinite(sp->speed_of_sound_m_s) || !validate_screen(&sp->screen)) return false;
    for (int i = 0; i < sp->num_mics; ++i)
        if (!finite3(sp->mic_xyz_m[i]) || !finite3(sp->mic_axis[i])) return false;
    for (int i = 0; i < room->count; ++i)
        if (!finite3(sp->emitters[i].position) || !finite3(sp->emitters[i].direction)) return false;
    if (!p->enabled && !sp->include_direct && !room->settings.enabled && !room->spatial.include_direct) return true;
    // Skip redundant solves when neither room parameters nor spatial/screen geometry changed.
    if (!memcmp(p,&room->settings,sizeof *p) && !memcmp(sp,&room->spatial,sizeof *sp)) return true;
    int slot = 0;
    while (slot < slots && atomic_exchange(&room->busy[slot], true)) ++slot;
    if (slot == slots) return false;
    room->settings = *p;
    room->spatial = *sp;
    Response *r = &room->state[slot];
    clear_tail(r);
    memset(r->tap_count, 0, sizeof r->tap_count);
    r->enabled = p->enabled || sp->include_direct;
    r->reflections = p->enabled;
    r->count = room->count;
    r->microphones = sp->num_mics;
    if (r->enabled) {
        const Screen3D scr = build_screen3d(&sp->screen);
        double w = simd_clamp(p->width, 5.0, 36.0);
        double l = simd_clamp(p->length, 5.0, 48.0);
        double h = simd_clamp(p->height, 2.6, 24.0);
        double a = simd_clamp(p->walls, 0.03, 0.98);
        double b = simd_clamp(p->floor, 0.03, 0.98);
        double c = simd_clamp(p->ceiling, 0.03, 0.98);
        double air = simd_clamp(p->air, 0.0, 0.05);
        double speed = simd_clamp(sp->speed_of_sound_m_s, 300.0, 380.0);
        double surface = 2.0 * (w * l + h * (w + l));
        double area = 2.0 * h * (w + l) * a + w * l * (b + c);
        double alpha_mean = simd_clamp(area / surface, 0.03, 0.98);
        double volume = w * l * h;
        double t60 = simd_clamp(0.161 * volume / area, 0.12, 12.0);
        double mean = 4.0 * volume / (surface * speed);
        const double scale[lines] = {
            .53, .58, .63, .69, .75, .81, .88, .95,
            1.03, 1.11, 1.19, 1.28, 1.37, 1.46, 1.56, 1.67
        };
        r->pole = exp(-2.0 * M_PI * simd_clamp(11000.0 - 7000.0 * a - 90000.0 * air, 1500.0, 12000.0) / room->rate);
        const int max_delay = room->capacity - 4;
        const double clamped_mean = simd_clamp(mean, 0.015, 0.072);
        const double loop_rate = -3.0 / t60 - 0.05 * air * speed;
        int max_len = 0;
        for (int k = 0; k < lines; ++k) {
            int target_len = (int)round(room->rate * clamped_mean * scale[k]);
            int len_k = select_coprime_prime_delay(target_len, 5, max_delay, r->length, k);
            r->length[k] = len_k;
            if (len_k > max_len) max_len = len_k;
            r->loop[k] = exp10(loop_rate * (len_k / room->rate));
        }
        r->max_length = max_len;
        const double *origin = sp->floor_center;
        const double surfaces[6] = {origin[0]-w/2, origin[0]+w/2, origin[1]-l/2,
                                    origin[1]+l/2, origin[2], origin[2]+h};
        const double ray_norm = 1.0 / sqrt((double)lines);
        const double fallback_d = mean * speed;
        for (int z = 0; z < room->count; ++z) {
            const PSPAcousticEmitter *source = &sp->emitters[z];
            const simd_double3 src_v = load3(source->position);
            const simd_double3 src_dir = load3(source->direction);
            const double h_src = scr.enabled ? simd_dot(src_v - scr.p0, scr.n) : 0.0;
            for (int k = 0; k < lines; ++k) {
                const simd_double3 u_v = load3(kRayDirs[k]);
                int hit_face = 0;
                double d_wall = ray_wall_hit(src_v, u_v, surfaces, fallback_d, &hit_face);
                double screen_gain = 1.0;

                if (scr.enabled) {
                    const double dn = simd_dot(u_v, scr.n);
                    double w_lid = 0.0;
                    double t_lid = 0.0;
                    if (fabs(dn) > 1.0e-9) {
                        t_lid = simd_dot(scr.p0 - src_v, scr.n) / dn;
                        if (t_lid > 0.005 && t_lid < d_wall) {
                            const simd_double3 rel = src_v + t_lid * u_v - scr.p0;
                            w_lid = screen_footprint(&scr, simd_dot(rel, scr.tx), simd_dot(rel, scr.ty));
                        }
                    }
                    const double w_eff = w_lid * louver_closure(&scr, u_v);
                    const simd_double3 n_ref = (scr.axis == 3) ? scr.slat_n : scr.n;
                    const double dn_ref = simd_dot(u_v, n_ref);
                    if (w_eff > 1.0e-3 && h_src < -0.005 && dn > 0.0 && dn_ref > 0.0 && scr.refl_open > 1.0e-4) {
                        const simd_double3 p_lid = src_v + t_lid * u_v;
                        const double rim_g = screen_rim_transmission(&scr, src_v, p_lid);
                        const double g_refl = w_eff * scr.refl_open * rim_g;
                        const double g_thru = ((1.0 - w_eff) + w_eff * (1.0 - scr.open_gate) * scr.tau_panel) * rim_g;
                        screen_gain = simd_length((simd_double2){g_refl, g_thru});
                        if (g_refl >= g_thru) {
                            const simd_double3 u_refl = u_v - (2.0 * dn_ref) * n_ref;
                            int face_refl = hit_face;
                            const double d_after = ray_wall_hit(p_lid, u_refl, surfaces, fallback_d, &face_refl);
                            d_wall = t_lid + d_after;
                            hit_face = face_refl;
                        }
                    } else {
                        const simd_double3 p_wall = src_v + d_wall * u_v;
                        screen_gain = screen_lid_transmission(&scr, src_v, p_wall)
                                    * screen_rim_transmission(&scr, src_v, p_wall);
                    }
                }

                const double alpha_w = wall_alpha(hit_face, a, b, c);
                const int d_samp = (int)llround(simd_clamp((d_wall / speed - sp->advance_seconds) * room->rate, 1.0, (double)max_delay));
                const double rad = pattern3(src_dir, u_v, source->cardioid);
                r->inject_delay[z][k] = d_samp;
                r->inject_gain[z][k] = screen_gain * ray_norm * sqrt(1.0 - alpha_w) * exp10(-0.05 * air * d_wall) * rad;
            }
        }
        const simd_double3 origin_v = load3(origin);
        for (int ch = 0; ch < sp->num_mics; ++ch) {
            const simd_double3 mic_v = load3(sp->mic_xyz_m[ch]);
            const simd_double3 mic_ax = load3(sp->mic_axis[ch]);
            const double directivity = simd_clamp(p->cardioid[ch], 0.0, 1.0);
            for (int z = 0; z < room->count; ++z) {
                const PSPAcousticEmitter *source = &sp->emitters[z];
                const simd_double3 src_v = load3(source->position);
                const simd_double3 src_dir = load3(source->direction);
                const double h_src = scr.enabled ? simd_dot(src_v - scr.p0, scr.n) : 0.0;

                if (p->enabled) {
                    for (int f = 0; f < 6; ++f) {
                        const int ax = f / 2;
                        double image_arr[3] = {src_v.x, src_v.y, src_v.z};
                        image_arr[ax] = 2.0 * surfaces[f] - image_arr[ax];
                        const simd_double3 img_v = load3(image_arr);
                        const simd_double3 incident = img_v - mic_v;
                        const double d = fmax(0.1, simd_length(incident));
                        const double alpha = wall_alpha(f, a, b, c);
                        simd_double3 emitted = -incident;
                        switch (ax) {
                        case 0: emitted.x = incident.x; break;
                        case 1: emitted.y = incident.y; break;
                        default: emitted.z = incident.z; break;
                        }
                        double screen_g = 1.0;
                        if (scr.enabled) {
                            const double denom_w = sp->mic_xyz_m[ch][ax] - image_arr[ax];
                            const double t_w = fabs(denom_w) > 1.0e-9
                                ? simd_clamp((surfaces[f] - image_arr[ax]) / denom_w, 0.0, 1.0)
                                : 0.5;
                            const simd_double3 p_wall = img_v + t_w * (mic_v - img_v);
                            screen_g = screen_lid_transmission(&scr, src_v, p_wall)
                                     * screen_rim_transmission(&scr, src_v, p_wall)
                                     * screen_lid_transmission(&scr, p_wall, mic_v)
                                     * screen_belly_transmission(&scr, p_wall, mic_v);
                        }
                        const double pickup = pattern3(mic_ax, incident, directivity);
                        const double radiation = pattern3(src_dir, emitted, source->cardioid);
                        const double gain = screen_g * sp->air_density_kg_m3 * sqrt(1.0 - alpha)
                                          * exp10(-0.05 * air * d) * pickup * radiation / (4.0 * M_PI * d);
                        const double samples = (d / speed - sp->advance_seconds) * room->rate;
                        append_image_tap(r, ch, z, max_delay, samples, gain);

                        // Specular lid-to-wall early reflection (source -> inner lid -> wall f -> mic).
                        if (scr.enabled && scr.refl_open > 1.0e-4 && h_src < -0.005) {
                            const simd_double3 src_lid = src_v - (2.0 * h_src) * scr.n;
                            const simd_double3 dir_lid = src_dir - (2.0 * simd_dot(src_dir, scr.n)) * scr.n;
                            double lw_arr[3] = {src_lid.x, src_lid.y, src_lid.z};
                            lw_arr[ax] = 2.0 * surfaces[f] - lw_arr[ax];
                            const double denom_lw = sp->mic_xyz_m[ch][ax] - lw_arr[ax];
                            if (fabs(denom_lw) > 1.0e-9) {
                                const double t_lw = (surfaces[f] - lw_arr[ax]) / denom_lw;
                                if (t_lw > 1.0e-4 && t_lw < 1.0 - 1.0e-4) {
                                    const simd_double3 img_lw = load3(lw_arr);
                                    const simd_double3 p_wall = img_lw + t_lw * (mic_v - img_lw);
                                    const bool in_box =
                                        (ax == 0 || (p_wall.x >= surfaces[0] && p_wall.x <= surfaces[1])) &&
                                        (ax == 1 || (p_wall.y >= surfaces[2] && p_wall.y <= surfaces[3])) &&
                                        (ax == 2 || (p_wall.z >= surfaces[4] && p_wall.z <= surfaces[5]));
                                    const double h_wall = simd_dot(p_wall - scr.p0, scr.n);
                                    if (in_box && h_wall < -0.005) {
                                        const double t_l = (-h_src) / (-h_src - h_wall);
                                        const simd_double3 p_lid = src_lid + t_l * (p_wall - src_lid);
                                        const simd_double3 rel_l = p_lid - scr.p0;
                                        const double w_lid = screen_footprint(&scr,
                                                                              simd_dot(rel_l, scr.tx),
                                                                              simd_dot(rel_l, scr.ty));
                                        if (w_lid > 1.0e-3) {
                                            const double rim_g = screen_rim_transmission(&scr, src_v, p_lid);
                                            const double mic_leg_g = screen_lid_transmission(&scr, p_wall, mic_v)
                                                                   * screen_belly_transmission(&scr, p_wall, mic_v);
                                            const simd_double3 inc_lw = img_lw - mic_v;
                                            const double d_lw = fmax(0.1, simd_length(inc_lw));
                                            simd_double3 emit_lw = -inc_lw;
                                            switch (ax) {
                                            case 0: emit_lw.x = inc_lw.x; break;
                                            case 1: emit_lw.y = inc_lw.y; break;
                                            default: emit_lw.z = inc_lw.z; break;
                                            }
                                            const double pick_lw = pattern3(mic_ax, inc_lw, directivity);
                                            const double rad_lw = pattern3(dir_lid, emit_lw, source->cardioid);
                                            const double gain_lw = (w_lid * scr.refl_open * rim_g * mic_leg_g)
                                                                 * sp->air_density_kg_m3 * sqrt(1.0 - alpha)
                                                                 * exp10(-0.05 * air * d_lw) * pick_lw * rad_lw
                                                                 / (4.0 * M_PI * d_lw);
                                            const double samp_lw = (d_lw / speed - sp->advance_seconds) * room->rate;
                                            append_image_tap(r, ch, z, max_delay, samp_lw, gain_lw);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (sp->include_direct) {
                    const simd_double3 incident = src_v - mic_v;
                    const double d = fmax(0.1, simd_length(incident));
                    const double screen_g = screen_lid_transmission(&scr, src_v, mic_v)
                                          * screen_rim_transmission(&scr, src_v, mic_v);
                    const double pickup = pattern3(mic_ax, incident, directivity);
                    const double radiation = pattern3(src_dir, -incident, source->cardioid);
                    const double gain = screen_g * sp->air_density_kg_m3 * exp10(-0.05 * air * d)
                                      * pickup * radiation / (4.0 * M_PI * d);
                    append_image_tap(r, ch, z, max_delay, (d / speed - sp->advance_seconds) * room->rate, gain);

                    if (scr.enabled && scr.refl_open > 1.0e-4 && h_src < -0.005) {
                        const double h_mic = simd_dot(mic_v - scr.p0, scr.n);
                        if (h_mic < -0.005) {
                            const simd_double3 src_lid = src_v - (2.0 * h_src) * scr.n;
                            const simd_double3 dir_lid = src_dir - (2.0 * simd_dot(src_dir, scr.n)) * scr.n;
                            const double t_l = (-h_src) / (-h_src - h_mic);
                            const simd_double3 p_lid = src_lid + t_l * (mic_v - src_lid);
                            const simd_double3 rel_l = p_lid - scr.p0;
                            const double w_lid = screen_footprint(&scr,
                                                                  simd_dot(rel_l, scr.tx),
                                                                  simd_dot(rel_l, scr.ty));
                            if (w_lid > 1.0e-3) {
                                const double rim_g = screen_rim_transmission(&scr, src_v, p_lid);
                                const simd_double3 inc_l = src_lid - mic_v;
                                const double d_l = fmax(0.1, simd_length(inc_l));
                                const double pick_l = pattern3(mic_ax, inc_l, directivity);
                                const double rad_l = pattern3(dir_lid, -inc_l, source->cardioid);
                                const double gain_l = (w_lid * scr.refl_open * rim_g) * sp->air_density_kg_m3
                                                    * exp10(-0.05 * air * d_l) * pick_l * rad_l / (4.0 * M_PI * d_l);
                                append_image_tap(r, ch, z, max_delay, (d_l / speed - sp->advance_seconds) * room->rate, gain_l);
                            }
                        }
                    }
                }
            }
            // Loop recirculation (1 - gamma^2)^(-1/2) already supplies Sabine's 1 / sqrt(alpha_mean);
            // normalize late diffuse taps by sqrt((1 - alpha_mean) / surface) to avoid over-driving low-alpha halls.
            const double diff_gain = 0.082 * sp->air_density_kg_m3 * (1.0 - 0.42 * directivity)
                                   * sqrt((1.0 - alpha_mean) / surface);
            const double base_ph = 0.71 + simd_dot(mic_v - origin_v, (simd_double3){1.7, 2.1, 0.8});
            for (int k = 0; k < lines; ++k) {
                const double kd = (double)k;
                const double phase = fma(kd + 1.0, base_ph, 0.37 * kd * kd);
                r->diffuse[ch][k] = sin(phase) * diff_gain;
            }
        }
    }
    int old = atomic_exchange(&room->pending, slot);
    if (old >= 0) atomic_store(&room->busy[old], false);
    return true;
}

static void step(Response *r, int cap, const double *in, double *pressure, int stride, int channels, int frame, double gain) {
    if (!r->enabled) return;
    const int zones = r->count;
    _Alignas(32) double delayed[lines] = {0};
    for (int z = 0; z < zones; ++z) r->history[z * cap + r->cursor] = (float)in[z];
    if (r->reflections) {
        _Alignas(32) double x_in[lines];
        if (__builtin_expect(r->valid >= r->max_length, 1)) {
            for (int k = 0; k < lines; ++k) {
                x_in[k] = (double)r->history[(zones + k) * cap + r->position[k]];
            }
        } else {
            for (int k = 0; k < lines; ++k) {
                x_in[k] = r->valid >= r->length[k] ? (double)r->history[(zones + k) * cap + r->position[k]] : 0.0;
            }
        }
        const simd_double4 pole_v = (simd_double4)r->pole;
        const simd_double4 *xv = (const simd_double4 *)x_in;
        const simd_double4 *lv = (const simd_double4 *)r->loop;
        simd_double4 *lpv = (simd_double4 *)r->lp;
        simd_double4 *dlv = (simd_double4 *)delayed;
        for (int b = 0; b < lines / 4; ++b) {
            const simd_double4 lp_b = fma(pole_v, lpv[b] - xv[b], xv[b]);
            lpv[b] = lp_b;
            dlv[b] = lp_b * lv[b];
        }
        _Alignas(32) double scattered[lines] = {0};
        mix_hadamard16(delayed, scattered);
        for (int z = 0; z < zones; ++z) {
            const float *zh = r->history + z * cap;
            const int *idel = r->inject_delay[z];
            const double *igain = r->inject_gain[z];
            for (int k = 0; k < lines; ++k) {
                const int d = idel[k];
                if (d <= r->valid) {
                    int j = r->cursor - d;
                    if (j < 0) j += cap;
                    scattered[k] = fma((double)zh[j], igain[k], scattered[k]);
                }
            }
        }
        for (int k = 0; k < lines; ++k) {
            r->history[(zones + k) * cap + r->position[k]] = (float)scattered[k];
            if (++r->position[k] >= r->length[k]) r->position[k] = 0;
        }
    }
    const simd_double4 *dlv = (const simd_double4 *)delayed;
    const simd_double4 dl0 = dlv[0], dl1 = dlv[1], dl2 = dlv[2], dl3 = dlv[3];
    for (int ch = 0; ch < channels && ch < r->microphones; ++ch) {
        const simd_double4 *df = (const simd_double4 *)r->diffuse[ch];
        double wet = simd_reduce_add(fma(dl0, df[0], fma(dl1, df[1], fma(dl2, df[2], dl3 * df[3]))));
        for (int z = 0; z < zones; ++z) {
            const float *history = r->history + z * cap;
            const int nt = r->tap_count[ch][z];
            for (int f = 0; f < nt; ++f) {
                const ImageTap t = r->image[ch][z][f];
                const int d0 = t.delay - 1;  // newest node; >= 0 because delay >= 1
                if (d0 > r->valid) continue;
                int j = r->cursor - d0;
                if (j < 0) j += cap;
                if (__builtin_expect(t.delay + 2 <= r->valid, 1)) {
                    const int j1 = j ? j - 1 : cap - 1;
                    const int j2 = j1 ? j1 - 1 : cap - 1;
                    const int j3 = j2 ? j2 - 1 : cap - 1;
                    wet = fma(t.w[0], (double)history[j], wet);
                    wet = fma(t.w[1], (double)history[j1], wet);
                    wet = fma(t.w[2], (double)history[j2], wet);
                    wet = fma(t.w[3], (double)history[j3], wet);
                } else {
                    // Initial fill: nodes older than the written history read as silence.
                    for (int i = 0; i < 4 && d0 + i <= r->valid; ++i) {
                        wet = fma(t.w[i], (double)history[j], wet);
                        j = j ? j - 1 : cap - 1;
                    }
                }
            }
        }
        pressure[(size_t)ch * stride + frame] = fma(gain, wet, pressure[(size_t)ch * stride + frame]);
    }
    if (++r->cursor == cap) r->cursor = 0;
    if (r->valid < cap) r->valid++;
}

void psp_room_render(PSPRoom *room, const double *in, double *pressure, int stride, int channels, int frames) {
    if (!room || !in || !pressure || frames < 1 || channels < 1 || stride < frames) return;
    bool started = room->started;
    room->started = true;
    if (!room->remaining && atomic_load(&room->pending) >= 0) {
        room->previous = room->current;
        room->current = atomic_exchange(&room->pending,-1);
        room->remaining = started ? room->fade : 0;
        if (!started) atomic_store(&room->busy[room->previous], false);
    }
    if (!room->remaining && !room->state[room->current].enabled) return;
    for (int i = 0; i < frames; ++i) {
        double alpha = 1.0 - (double)room->remaining/room->fade;
        step(&room->state[room->current], room->capacity, in+(size_t)room->count*i, pressure, stride, channels, i, alpha);
        if (room->remaining) {
            step(&room->state[room->previous], room->capacity, in+(size_t)room->count*i, pressure, stride, channels, i, 1-alpha);
            if (--room->remaining == 0) atomic_store(&room->busy[room->previous], false);
        }
    }
}
