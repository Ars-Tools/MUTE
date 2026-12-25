#include "psp_room.h"
#include <Accelerate/Accelerate.h>
#include <simd/simd.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

enum { lines = 16, slots = 4 };
/* Image-source tap: 4-point cubic Lagrange fractional delay around `delay` (nodes at delay - 1 .. delay + 2)
 * with the path gain folded into the weights. */
typedef struct { int delay; double w[4]; } ImageTap;
typedef struct {
    bool enabled;
    int count, paths, microphones;
    bool reflections;
    ImageTap image[PSP_ROOM_MAX_RECEIVERS][PSP_ROOM_MAX_EMITTERS][7];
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
        !isfinite(sp->speed_of_sound_m_s)) return false;
    for (int i = 0; i < sp->num_mics; ++i)
        if (!finite3(sp->mic_xyz_m[i]) || !finite3(sp->mic_axis[i])) return false;
    for (int i = 0; i < room->count; ++i)
        if (!finite3(sp->emitters[i].position) || !finite3(sp->emitters[i].direction)) return false;
    if (!p->enabled && !sp->include_direct && !room->settings.enabled && !room->spatial.include_direct) return true;
    // Ignore unrelated instrument changes (e.g. a lid tilt) to preserve the tail.
    if (!memcmp(p,&room->settings,sizeof *p) && !memcmp(sp,&room->spatial,sizeof *sp)) return true;
    int slot = 0;
    while (slot < slots && atomic_exchange(&room->busy[slot], true)) ++slot;
    if (slot == slots) return false;
    room->settings = *p;
    room->spatial = *sp;
    Response *r = &room->state[slot];
    clear_tail(r);
    r->enabled = p->enabled || sp->include_direct;
    r->reflections = p->enabled;
    r->count = room->count;
    r->microphones = sp->num_mics;
    r->paths = (p->enabled ? 6 : 0) + (sp->include_direct ? 1 : 0);
    if (r->enabled) {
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
        for (int z = 0; z < room->count; ++z) {
            const PSPAcousticEmitter *source = &sp->emitters[z];
            const simd_double3 src_dir = load3(source->direction);
            for (int k = 0; k < lines; ++k) {
                const double *u = kRayDirs[k];
                double d_wall = mean * speed;
                int hit_face = 0;
                double t_best = 1.0e9;
                for (int j = 0; j < 3; ++j) {
                    if (fabs(u[j]) > 1.0e-9) {
                        int face = (u[j] > 0.0) ? (2 * j + 1) : (2 * j);
                        double tj = (surfaces[face] - source->position[j]) / u[j];
                        if (tj > 0.05 && tj < t_best) {
                            t_best = tj;
                            hit_face = face;
                        }
                    }
                }
                if (t_best < 1.0e8) d_wall = t_best;
                const double alpha_w = wall_alpha(hit_face, a, b, c);
                const int d_samp = (int)llround(simd_clamp((d_wall / speed - sp->advance_seconds) * room->rate, 1.0, (double)max_delay));
                const double rad = pattern3(src_dir, load3(u), source->cardioid);
                r->inject_delay[z][k] = d_samp;
                r->inject_gain[z][k] = ray_norm * sqrt(1.0 - alpha_w) * exp10(-0.05 * air * d_wall) * rad;
            }
        }
        const simd_double3 origin_v = load3(origin);
        for (int ch = 0; ch < sp->num_mics; ++ch) {
            const simd_double3 mic_v = load3(sp->mic_xyz_m[ch]);
            const simd_double3 mic_ax = load3(sp->mic_axis[ch]);
            const double directivity = simd_clamp(p->cardioid[ch], 0.0, 1.0);
            for (int z = 0; z < room->count; ++z) {
                const PSPAcousticEmitter *source = &sp->emitters[z];
                const simd_double3 src_dir = load3(source->direction);
                for (int f = 0; f < r->paths; ++f) {
                    const bool direct = !p->enabled || f == 6;
                    double image_arr[3];
                    memcpy(image_arr, source->position, sizeof image_arr);
                    if (!direct) image_arr[f / 2] = 2.0 * surfaces[f] - image_arr[f / 2];
                    const simd_double3 img_v = load3(image_arr);
                    const simd_double3 incident = img_v - mic_v;
                    const double d = fmax(0.1, simd_length(incident));
                    const double samples = simd_clamp((d / speed - sp->advance_seconds) * room->rate, 1.0, (double)(room->capacity - 4));
                    const double alpha = direct ? 0.0 : wall_alpha(f, a, b, c);
                    simd_double3 emitted = -incident;
                    if (!direct) {
                        switch (f / 2) {
                        case 0: emitted.x = incident.x; break;
                        case 1: emitted.y = incident.y; break;
                        default: emitted.z = incident.z; break;
                        }
                    }
                    const double pickup = pattern3(mic_ax, incident, directivity);
                    const double radiation = pattern3(src_dir, emitted, source->cardioid);
                    const double gain = sp->air_density_kg_m3 * sqrt(1.0 - alpha) * exp10(-0.05 * air * d)
                                      * pickup * radiation / (4.0 * M_PI * d);
                    const double s_floor = floor(samples);
                    const double u = samples - s_floor;
                    // Lagrange basis at nodes -1, 0, 1, 2 for a delay of s_floor + u: flat to -1.07 dB
                    // at fs/4 (linear interpolation: -3.01 dB), unity and exact at u = 0.
                    r->image[ch][z][f] = (ImageTap){(int)s_floor, {
                        gain * (-u * (u - 1.0) * (u - 2.0) / 6.0),
                        gain * ((u + 1.0) * (u - 1.0) * (u - 2.0) / 2.0),
                        gain * (-(u + 1.0) * u * (u - 2.0) / 2.0),
                        gain * ((u + 1.0) * u * (u - 1.0) / 6.0)}};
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
            for (int f = 0; f < r->paths; ++f) {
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
