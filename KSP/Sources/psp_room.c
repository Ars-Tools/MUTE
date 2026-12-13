#include "psp_room.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

enum { lines = 8, slots = 4 };
typedef struct { int delay; double fraction, gain; } ImageTap;
typedef struct {
    bool enabled;
    int count, paths, microphones;
    bool reflections;
    ImageTap image[PSP_ROOM_MAX_RECEIVERS][PSP_ROOM_MAX_EMITTERS][7];
    double diffuse[PSP_ROOM_MAX_RECEIVERS][lines], loop[lines], lp[lines], pole;
    int length[lines], position[lines], first[lines];
    double injection[lines];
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
    PSPRoom *room = calloc(1, sizeof *room);
    if (!room) return NULL;
    room->rate = rate;
    room->count = count;
    room->capacity = (int)ceil(rate * 0.30) + 2;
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

static double distance3(const double *a, const double *b) {
    return sqrt((a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1]) + (a[2]-b[2])*(a[2]-b[2]));
}

static double bounded(double x, double lo, double hi) { return fmin(hi, fmax(lo, x)); }

static double pattern(const double axis[3], const double ray[3], double amount) {
    double norm = 0, length = 0, dot = 0;
    for (int i = 0; i < 3; ++i) {
        norm += axis[i]*axis[i];
        length += ray[i]*ray[i];
        dot += axis[i]*ray[i];
    }
    if (norm * length < 1e-20) return 1;
    return 1 - .5 * bounded(amount, 0, 1) * (1 - bounded(dot / sqrt(norm*length), -1, 1));
}

static bool finite3(const double a[3]) {
    return isfinite(a[0]) && isfinite(a[1]) && isfinite(a[2]);
}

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
        double w = bounded(p->width, 5, 36), l = bounded(p->length, 5, 48), h = bounded(p->height, 2.6, 24);
        double a = bounded(p->walls, .03, .98), b = bounded(p->floor, .03, .98), c = bounded(p->ceiling, .03, .98);
        double air = bounded(p->air, 0, .05);
        double speed = bounded(sp->speed_of_sound_m_s, 300, 380);
        double area = 2*h*(w+l)*a + w*l*(b+c);
        double volume = w*l*h;
        double t60 = bounded(.161*volume/area, .12, 12);
        double mean = 4*volume/(2*(w*l+h*(w+l))*speed);
        const double scale[lines] = {.61,.71,.83,.93,1.07,1.19,1.31,1.43};
        r->pole = exp(-2*M_PI*bounded(11000 - 7000*a - 90000*air, 1500, 12000)/room->rate);
        for (int k = 0; k < lines; ++k) {
            r->first[k] = k % room->count;
            int copies = 1 + (lines - 1 - r->first[k]) / room->count;
            r->injection[k] = ((k/room->count) % 2 ? -1.0 : 1.0) / sqrt((double)copies);
            r->length[k] = (int)round(room->rate * bounded(mean, .015, .072) * scale[k]) | 1;
            double t = r->length[k]/room->rate;
            r->loop[k] = pow(10, -3*t/t60 - air*speed*t/20);
        }
        const double *origin = sp->floor_center;
        const double surfaces[6] = {origin[0]-w/2, origin[0]+w/2, origin[1]-l/2,
                                    origin[1]+l/2, origin[2], origin[2]+h};
        for (int ch = 0; ch < sp->num_mics; ++ch) {
            const double *mic = sp->mic_xyz_m[ch];
            const double directivity = bounded(p->cardioid[ch], 0, 1);
            for (int z = 0; z < room->count; ++z) {
                const PSPAcousticEmitter *source = &sp->emitters[z];
                for (int f = 0; f < r->paths; ++f) {
                    bool direct = !p->enabled || f == 6;
                    double image[3];
                    memcpy(image, source->position, sizeof image);
                    if (!direct) image[f/2] = 2*surfaces[f] - image[f/2];
                    double d = fmax(.1, distance3(image, mic));
                    double samples = bounded((d/speed - sp->advance_seconds)*room->rate, 1, room->capacity-2);
                    double alpha = direct ? 0 : (f < 4 ? a : (f == 4 ? b : c));
                    double incident[3], emitted[3];
                    for (int j = 0; j < 3; ++j) {
                        incident[j] = image[j]-mic[j];
                        emitted[j] = (!direct && j == f/2) ? incident[j] : -incident[j];
                    }
                    double pickup = pattern(sp->mic_axis[ch], incident, directivity);
                    double radiation = pattern(source->direction, emitted, source->cardioid);
                    double gain = sp->air_density_kg_m3*sqrt(1-alpha)*pow(10,-air*d/20)*pickup*radiation/(4*M_PI*d);
                    r->image[ch][z][f] = (ImageTap){(int)samples,samples-floor(samples),gain};
                }
            }
            for (int k = 0; k < lines; ++k) {
                double phase = (k+1)*(.71 + (mic[0]-origin[0])*1.7 + (mic[1]-origin[1])*2.1 + (mic[2]-origin[2])*.8);
                r->diffuse[ch][k] = sin(phase)*.065*(1-.42*directivity)/sqrt(area);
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
    double delayed[lines] = {0}, sum = 0;
    for (int z = 0; z < zones; ++z) r->history[z*cap+r->cursor] = (float)in[z];
    if (r->reflections) {
        for (int k = 0; k < lines; ++k) {
            double x = r->valid >= r->length[k] ? r->history[(zones+k)*cap+r->position[k]] : 0;
            r->lp[k] = x + r->pole*(r->lp[k]-x);
            delayed[k] = r->lp[k] * r->loop[k];
            sum += delayed[k];
        }
        for (int k = 0; k < lines; ++k) {
            // Feed all emitters, including those beyond the eight delay lines.
            double input = 0;
            for (int z = r->first[k]; z < zones; z += lines) input += in[z];
            input *= r->injection[k];
            r->history[(zones+k)*cap+r->position[k]] = (float)(input + delayed[k] - (2.0/lines)*sum);
            if (++r->position[k] >= r->length[k]) r->position[k] = 0;
        }
    }
    for (int ch = 0; ch < channels && ch < r->microphones; ++ch) {
        double wet = 0;
        for (int k = 0; k < lines; ++k) wet += delayed[k]*r->diffuse[ch][k];
        for (int z = 0; z < zones; ++z) {
            const float *history = r->history + z*cap;
            for (int f = 0; f < r->paths; ++f) {
                const ImageTap t = r->image[ch][z][f];
                if (t.delay > r->valid) continue;
                int j = r->cursor - t.delay;
                if (j < 0) j += cap;
                double previous = t.delay < r->valid ? history[j ? j-1 : cap-1] : 0;
                wet += t.gain * (history[j]*(1-t.fraction) + previous*t.fraction);
            }
        }
        pressure[(size_t)ch*stride+frame] += gain * wet;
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
