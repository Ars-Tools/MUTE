//
//  Visualise+LinLin.metal
//  MUTE
//
//  Created by Kota on 1/5/26.
//
#include <metal_stdlib>
using namespace metal;

constant float gspPi = 3.1415926535897932384626433832795;

struct GSPMetalAxis {
    float scale;
    float offset;
    uint mode;
    float logBase;
    float minimumPositive;
};

struct GSPPlotUniforms {
    GSPMetalAxis x;
    GSPMetalAxis y;
};

struct GSPWaveformUniforms {
    GSPPlotUniforms plot;
    uint sampleCount;
    float sampleRate;
};

struct GSPSpectrumUniforms {
    GSPPlotUniforms plot;
    uint sampleCount;
    uint binCount;
    float sampleRate;
};

struct GSPComplexUniforms {
    GSPPlotUniforms plot;
    uint count;
};

struct GSPUnitCircleUniforms {
    GSPPlotUniforms plot;
    uint segmentCount;
};

struct GSPMeshUniforms {
    float4x4 modelViewProjection;
};

struct GSPPlotVertexOut {
    float4 position [[ position ]];
};

static inline float gsp_map_axis(float value, GSPMetalAxis axis) {
    float mapped = value;
    if (axis.mode == 1) {
        mapped = log(max(value, axis.minimumPositive)) / log(axis.logBase);
    }
    return fma(mapped, axis.scale, axis.offset);
}

static inline float2 gsp_map_point(float2 value, GSPPlotUniforms plot) {
    return float2(gsp_map_axis(value.x, plot.x), gsp_map_axis(value.y, plot.y));
}

kernel void gsp_waveform_vertices(device const float *samples [[ buffer(0) ]],
                                  device float2 *vertices [[ buffer(1) ]],
                                  constant GSPWaveformUniforms &uniforms [[ buffer(2) ]],
                                  uint id [[ thread_position_in_grid ]]) {
    if (id >= uniforms.sampleCount) {
        return;
    }

    float x = uniforms.sampleRate > 0 ? float(id) / uniforms.sampleRate : float(id);
    vertices[id] = gsp_map_point(float2(x, samples[id]), uniforms.plot);
}

kernel void gsp_real_dft_spectrum(device const float *samples [[ buffer(0) ]],
                                  device float2 *vertices [[ buffer(1) ]],
                                  device float *magnitudes [[ buffer(2) ]],
                                  constant GSPSpectrumUniforms &uniforms [[ buffer(3) ]],
                                  uint bin [[ thread_position_in_grid ]]) {
    if (bin >= uniforms.binCount || uniforms.sampleCount == 0) {
        return;
    }

    float real = 0;
    float imag = 0;
    float frequencyScale = -2 * gspPi * float(bin) / float(uniforms.sampleCount);

    for (uint sample = 0; sample < uniforms.sampleCount; ++sample) {
        float angle = frequencyScale * float(sample);
        float value = samples[sample];
        real += value * cos(angle);
        imag += value * sin(angle);
    }

    float magnitude = length(float2(real, imag)) / float(uniforms.sampleCount);
    float frequency = float(bin) * uniforms.sampleRate / float(uniforms.sampleCount);

    magnitudes[bin] = magnitude;
    vertices[bin] = gsp_map_point(float2(frequency, magnitude), uniforms.plot);
}

kernel void gsp_complex_vertices(device const float2 *points [[ buffer(0) ]],
                                 device float2 *vertices [[ buffer(1) ]],
                                 constant GSPComplexUniforms &uniforms [[ buffer(2) ]],
                                 uint id [[ thread_position_in_grid ]]) {
    if (id >= uniforms.count) {
        return;
    }

    vertices[id] = gsp_map_point(points[id], uniforms.plot);
}

kernel void gsp_unit_circle_vertices(device float2 *vertices [[ buffer(0) ]],
                                     constant GSPUnitCircleUniforms &uniforms [[ buffer(1) ]],
                                     uint id [[ thread_position_in_grid ]]) {
    if (id > uniforms.segmentCount) {
        return;
    }

    float theta = 2 * gspPi * float(id) / float(uniforms.segmentCount);
    vertices[id] = gsp_map_point(float2(cos(theta), sin(theta)), uniforms.plot);
}

kernel void gsp_project_mesh_vertices(device const float3 *vertices [[ buffer(0) ]],
                                      device float2 *projected [[ buffer(1) ]],
                                      constant GSPMeshUniforms &uniforms [[ buffer(2) ]],
                                      uint id [[ thread_position_in_grid ]]) {
    float4 clip = uniforms.modelViewProjection * float4(vertices[id], 1);
    float inverseW = abs(clip.w) > 1.0e-12 ? 1 / clip.w : 1;
    projected[id] = clip.xy * inverseW;
}

vertex GSPPlotVertexOut gsp_plot2d_vertex(constant GSPPlotUniforms &uniforms [[ buffer(0) ]],
                                          device const float *x [[ buffer(1) ]],
                                          device const float *y [[ buffer(2) ]],
                                          uint id [[ vertex_id ]]) {
    return {
        .position = float4(gsp_map_point(float2(x[id], y[id]), uniforms), 0, 1)
    };
}

vertex GSPPlotVertexOut gsp_plot2d_clip_vertex(device const float2 *vertices [[ buffer(0) ]],
                                               uint id [[ vertex_id ]]) {
    return {
        .position = float4(vertices[id], 0, 1)
    };
}

fragment half4 gsp_color_fragment(constant float4 &color [[ buffer(0) ]]) {
    return half4(color);
}
