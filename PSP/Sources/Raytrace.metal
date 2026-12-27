//
//  Raytrace.metal
//  MUTE — Metal 3.0 Hardware Ray Tracing Acoustic Kernel (`metal::raytracing`)
//         Canonical reference copy; runtime compilation in `GA+RayTrace3D+Metal.swift`
//         uses the same MSL source since `Package.swift` excludes `.metal` files.
//
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct MaterialGPU {
    float4 reflLo;          // Energy reflection (1 - alpha) for bands 0..3 (63..500 Hz)
    float4 reflHi;          // Energy reflection (1 - alpha) for bands 4..7 (1k..8k Hz)
    float4 scatteringPad;   // .x = mean scattering coefficient s in [0, 1]
};

struct ReceiverGPU {
    float4 posAndRadius;    // .xyz = position, .w = radius
};

struct RayTraceParamsGPU {
    float4 sourceAndSpeed;  // .xyz = sourcePos, .w = speedOfSound
    float4 airNpLo;         // Air energy attenuation m [Np/m] bands 0..3
    float4 airNpHi;         // Air energy attenuation m [Np/m] bands 4..7
    float4 timingAndCutoff; // .x = invBinDuration, .y = maxDistance, .z = energyThreshold, .w = 0
    uint4  counts;          // .x = rayCount, .y = maxBounces, .z = receiverCount, .w = binCount
    uint4  seedPad;         // .x = seed
};

static inline uint pcg_next(thread uint &state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

static inline float pcg_uniform(thread uint &state) {
    return float(pcg_next(state)) * (1.0f / 4294967296.0f);
}

static inline float3 sample_lambertian(float3 n, thread uint &rng) {
    float u1 = pcg_uniform(rng);
    float u2 = pcg_uniform(rng);
    float r = sqrt(u1);
    float phi = 6.28318530718f * u2;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0f, 1.0f - u1));

    float3 ref = (fabs(n.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    float3 t = normalize(cross(ref, n));
    float3 b = cross(n, t);
    return normalize(t * x + b * y + n * z);
}

kernel void ga_raytrace_3d_kernel(
    primitive_acceleration_structure accel       [[buffer(0)]],
    device const float4             *triNormals  [[buffer(1)]],
    device const uint               *triMatIds   [[buffer(2)]],
    device const MaterialGPU        *materials   [[buffer(3)]],
    device const ReceiverGPU        *receivers   [[buffer(4)]],
    constant RayTraceParamsGPU      &params      [[buffer(5)]],
    device atomic<float>            *histograms  [[buffer(6)]],
    uint                             tid         [[thread_position_in_grid]])
{
    uint rayCount      = params.counts.x;
    uint maxBounces    = params.counts.y;
    uint receiverCount = params.counts.z;
    uint binCount      = params.counts.w;
    if (tid >= rayCount) return;

    float3 sourcePos      = params.sourceAndSpeed.xyz;
    float  speedOfSound   = params.sourceAndSpeed.w;
    float  invBinDuration = params.timingAndCutoff.x;
    float  maxDistance    = params.timingAndCutoff.y;
    float  energyThresh   = params.timingAndCutoff.z;
    uint   seed           = params.seedPad.x;

    float nRaysF = float(rayCount);
    uint rng = (tid + 1u) * 1973u ^ (seed * 9277u + 26699u);
    float z = 1.0f - 2.0f * (float(tid) + 0.5f) / nRaysF;
    float rXY = sqrt(max(0.0f, 1.0f - z * z));
    float goldenAngle = 2.39996322972865332f;
    float phi = goldenAngle * float(tid) + float(seed & 1023u) * 0.006135923f;

    float3 origin = sourcePos;
    float3 dir = normalize(float3(rXY * cos(phi), rXY * sin(phi), z));

    float initEnergy = 1.0f / nRaysF;
    float4 energyLo = float4(initEnergy);
    float4 energyHi = float4(initEnergy);
    float totalDist = 0.0f;

    intersector<triangle_data> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);

    for (uint bounce = 0u; bounce <= maxBounces; ++bounce) {
        float remDist = maxDistance - totalDist;
        if (remDist <= 1e-4f) break;

        ray r;
        r.origin = origin;
        r.direction = dir;
        r.min_distance = 1e-4f;
        r.max_distance = remDist;

        auto res = inter.intersect(r, accel);
        bool hitWall = (res.type == intersection_type::triangle);
        float segLen = hitWall ? res.distance : remDist;

        for (uint recIdx = 0u; recIdx < receiverCount; ++recIdx) {
            float4 rec = receivers[recIdx].posAndRadius;
            float3 oc = rec.xyz - origin;
            float proj = dot(oc, dir);
            if (proj > 1e-4f && proj < segLen) {
                float d2 = dot(oc, oc) - proj * proj;
                float r2 = rec.w * rec.w;
                if (d2 < r2) {
                    float distAtRec = totalDist + proj;
                    float timeSec = distAtRec / speedOfSound;
                    uint bin = uint(timeSec * invBinDuration);
                    if (bin < binCount) {
                        float invArea = 1.0f / (3.14159265359f * r2);
                        float4 attLo = exp(-params.airNpLo * proj);
                        float4 attHi = exp(-params.airNpHi * proj);
                        float4 depLo = energyLo * attLo * invArea;
                        float4 depHi = energyHi * attHi * invArea;

                        uint base = (recIdx * binCount + bin) * 8u;
                        atomic_fetch_add_explicit(&histograms[base + 0u], depLo.x, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 1u], depLo.y, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 2u], depLo.z, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 3u], depLo.w, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 4u], depHi.x, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 5u], depHi.y, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 6u], depHi.z, memory_order_relaxed);
                        atomic_fetch_add_explicit(&histograms[base + 7u], depHi.w, memory_order_relaxed);
                    }
                }
            }
        }

        if (!hitWall) break;

        totalDist += segLen;
        energyLo *= exp(-params.airNpLo * segLen);
        energyHi *= exp(-params.airNpHi * segLen);

        uint triId = res.primitive_id;
        MaterialGPU mat = materials[triMatIds[triId]];
        energyLo *= mat.reflLo;
        energyHi *= mat.reflHi;

        float maxE = max(max(max(energyLo.x, energyLo.y), max(energyLo.z, energyLo.w)),
                         max(max(energyHi.x, energyHi.y), max(energyHi.z, energyHi.w)));
        if (maxE < energyThresh * initEnergy) break;

        float3 n = triNormals[triId].xyz;
        if (dot(n, dir) > 0.0f) n = -n;
        float3 hitPos = origin + dir * segLen;

        float uScatter = pcg_uniform(rng);
        float3 nextDir = (uScatter < mat.scatteringPad.x)
            ? sample_lambertian(n, rng)
            : normalize(dir - 2.0f * dot(dir, n) * n);

        origin = hitPos + n * 1e-4f;
        dir = nextDir;
    }
}
