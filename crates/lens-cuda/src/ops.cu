// lens-cuda's picture operations, compiled for the device at run time by
// NVRTC: pictures sampled into tensors, tensors blended back into pictures,
// whole or through an alpha plane, and ten-bit pictures turned to eight.
//
// Pictures are NV12 or P010: luma rows, then interleaved chroma rows at
// `chroma` bytes from the start, `pitch` bytes from one row to the next.
// Tensors are planar: each channel's rows in turn, as models take them.

// A 3x4 matrix, by rows, over (a, b, c, 1): one colour space to another.
struct Mat34 {
    float m[12];
};

// A 2x3 affine map, (x, y) -> (m0 x + m1 y + m2, m3 x + m4 y + m5).
struct Map {
    float m[6];
};

// A square of tensor pixels from `low` to `high`, blurred by `sigma`.
struct Mask {
    float low;
    float high;
    float sigma;
};

typedef unsigned long long u64;

__device__ __forceinline__ float clamp255(float v) {
    return fminf(fmaxf(v, 0.0f), 255.0f);
}

// A sample on an 8-bit scale: P010's ten bits sit at the top of 16.
template <typename T>
__device__ __forceinline__ float load(const unsigned char *row, int i);

template <>
__device__ __forceinline__ float load<unsigned char>(const unsigned char *row, int i) {
    return row[i];
}

template <>
__device__ __forceinline__ float load<unsigned short>(const unsigned char *row, int i) {
    return reinterpret_cast<const unsigned short *>(row)[i] * (1.0f / 256.0f);
}

// Pixel (x, y) in RGB, rounded and clipped to 0-255 as a decoder's RGB is;
// its chroma is the sample of its 2x2 block.
template <typename T>
__device__ float3 rgb(const unsigned char *picture, u64 pitch, u64 chroma, int x, int y,
                      const Mat34 &m) {
    const unsigned char *luma = picture + (u64)y * pitch;
    const unsigned char *uv = picture + chroma + (u64)(y / 2) * pitch;
    float Y = load<T>(luma, x);
    float U = load<T>(uv, (x / 2) * 2);
    float V = load<T>(uv, (x / 2) * 2 + 1);
    return make_float3(rintf(clamp255(m.m[0] * Y + m.m[1] * U + m.m[2] * V + m.m[3])),
                       rintf(clamp255(m.m[4] * Y + m.m[5] * U + m.m[6] * V + m.m[7])),
                       rintf(clamp255(m.m[8] * Y + m.m[9] * U + m.m[10] * V + m.m[11])));
}

// The weight of pixel `i`, which spans i - 0.5 to i + 0.5, in a footprint
// from `low` to `high`: how much of it the footprint covers.
__device__ __forceinline__ float overlap(int i, float low, float high) {
    return fmaxf(0.0f, fminf(i + 0.5f, high) - fmaxf(i - 0.5f, low));
}

// The picture's average over the footprint of a tensor pixel mapped to (u,
// v), `half_u` and `half_v` to each side: each pixel weighted by how much of
// it the footprint covers, as OpenCV's INTER_AREA resize averages.
template <typename T>
__device__ float3 area(const unsigned char *picture, u64 pitch, u64 chroma, int width,
                       int height, const Mat34 &to_rgb, float u, float v, float half_u,
                       float half_v, int edge) {
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    float total = 0.0f;
    int x_low = (int)ceilf(u - half_u - 0.5f), x_high = (int)floorf(u + half_u + 0.5f);
    int y_low = (int)ceilf(v - half_v - 0.5f), y_high = (int)floorf(v + half_v + 0.5f);
    for (int py = y_low; py <= y_high; py++) {
        float wy = overlap(py, v - half_v, v + half_v);
        for (int px = x_low; px <= x_high; px++) {
            float w = wy * overlap(px, u - half_u, u + half_u);
            if (w <= 0.0f) {
                continue;
            }
            total += w;
            int sx = px, sy = py;
            if (edge) {
                sx = min(max(sx, 0), width - 1);
                sy = min(max(sy, 0), height - 1);
            } else if (sx < 0 || sy < 0 || sx >= width || sy >= height) {
                continue;
            }
            float3 c = rgb<T>(picture, pitch, chroma, sx, sy, to_rgb);
            sum.x += w * c.x;
            sum.y += w * c.y;
            sum.z += w * c.z;
        }
    }
    float inverse = total > 0.0f ? 1.0f / total : 0.0f;
    return make_float3(sum.x * inverse, sum.y * inverse, sum.z * inverse);
}

// One thread a tensor pixel: the picture at `map` of it, bilinear as
// OpenCV's warpAffine and resize are, or, with `area` and a map that only
// scales and shrinks, averaged over the pixel's footprint as INTER_AREA is;
// black outside the picture or its edge repeated, rounded to 8 bits, then
// (value - mean) * scale per channel. The pixels past the extent are black,
// as a letterbox's are.
template <typename T>
__device__ void warp(const unsigned char *picture, u64 pitch, u64 chroma, int width,
                     int height, Mat34 to_rgb, Map map, int edge, int area_filter,
                     int extent_width, int extent_height, int out_width, int out_height,
                     float3 mean, float3 scale, float *tensor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out_width || y >= out_height) {
        return;
    }
    u64 plane = (u64)out_width * out_height;
    u64 at = (u64)y * out_width + x;
    if (x >= extent_width || y >= extent_height) {
        tensor[at] = -mean.x * scale.x;
        tensor[plane + at] = -mean.y * scale.y;
        tensor[2 * plane + at] = -mean.z * scale.z;
        return;
    }
    float u = map.m[0] * x + map.m[1] * y + map.m[2];
    float v = map.m[3] * x + map.m[4] * y + map.m[5];
    float half_u = 0.5f * fabsf(map.m[0]), half_v = 0.5f * fabsf(map.m[4]);
    if (area_filter && map.m[1] == 0.0f && map.m[3] == 0.0f &&
        (half_u > 0.5f || half_v > 0.5f)) {
        float3 c = area<T>(picture, pitch, chroma, width, height, to_rgb, u, v,
                           fmaxf(half_u, 0.5f), fmaxf(half_v, 0.5f), edge);
        tensor[at] = (rintf(c.x) - mean.x) * scale.x;
        tensor[plane + at] = (rintf(c.y) - mean.y) * scale.y;
        tensor[2 * plane + at] = (rintf(c.z) - mean.z) * scale.z;
        return;
    }
    float fu = floorf(u), fv = floorf(v);
    int x0 = (int)fu, y0 = (int)fv;
    float ax = u - fu, ay = v - fv;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            int px = x0 + dx, py = y0 + dy;
            float w = (dx ? ax : 1.0f - ax) * (dy ? ay : 1.0f - ay);
            if (edge) {
                px = min(max(px, 0), width - 1);
                py = min(max(py, 0), height - 1);
            } else if (px < 0 || py < 0 || px >= width || py >= height) {
                continue;
            }
            float3 c = rgb<T>(picture, pitch, chroma, px, py, to_rgb);
            sum.x += w * c.x;
            sum.y += w * c.y;
            sum.z += w * c.z;
        }
    }
    tensor[at] = (rintf(sum.x) - mean.x) * scale.x;
    tensor[plane + at] = (rintf(sum.y) - mean.y) * scale.y;
    tensor[2 * plane + at] = (rintf(sum.z) - mean.z) * scale.z;
}

extern "C" __global__ void warp_nv12(const unsigned char *picture, u64 pitch, u64 chroma,
                                     int width, int height, Mat34 to_rgb, Map map, int edge,
                                     int area_filter, int extent_width, int extent_height,
                                     int out_width, int out_height, float3 mean,
                                     float3 scale, float *tensor) {
    warp<unsigned char>(picture, pitch, chroma, width, height, to_rgb, map, edge,
                        area_filter, extent_width, extent_height, out_width, out_height,
                        mean, scale, tensor);
}

extern "C" __global__ void warp_p010(const unsigned char *picture, u64 pitch, u64 chroma,
                                     int width, int height, Mat34 to_rgb, Map map, int edge,
                                     int area_filter, int extent_width, int extent_height,
                                     int out_width, int out_height, float3 mean,
                                     float3 scale, float *tensor) {
    warp<unsigned short>(picture, pitch, chroma, width, height, to_rgb, map, edge,
                         area_filter, extent_width, extent_height, out_width, out_height,
                         mean, scale, tensor);
}

// How much of the mask covers tensor coordinate `t` along one axis: the
// square's side convolved with a Gaussian, in closed form.
__device__ __forceinline__ float cover(float t, const Mask &mask) {
    if (mask.sigma <= 0.0f) {
        return (t >= mask.low && t <= mask.high) ? 1.0f : 0.0f;
    }
    float k = 0.70710678f / mask.sigma;
    return 0.5f * (erff((t - mask.low) * k) - erff((t - mask.high) * k));
}

// The tensor, `width` by `height`, at (u, v), bilinear, its edge repeated,
// in RGB on a 0-255 scale: value * std + mean per channel, clipped.
__device__ float3 tensor_at(const float *tensor, int width, int height, float u, float v,
                            float3 mean, float3 std) {
    float fu = floorf(u), fv = floorf(v);
    int x0 = (int)fu, y0 = (int)fv;
    float ax = u - fu, ay = v - fv;
    u64 plane = (u64)width * height;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            int px = min(max(x0 + dx, 0), width - 1);
            int py = min(max(y0 + dy, 0), height - 1);
            float w = (dx ? ax : 1.0f - ax) * (dy ? ay : 1.0f - ay);
            u64 at = (u64)py * width + px;
            sum.x += w * tensor[at];
            sum.y += w * tensor[plane + at];
            sum.z += w * tensor[2 * plane + at];
        }
    }
    return make_float3(clamp255(sum.x * std.x + mean.x), clamp255(sum.y * std.y + mean.y),
                       clamp255(sum.z * std.z + mean.z));
}

// An alpha plane, `width` by `height`, at (u, v), bilinear, zero past its
// edge, clipped to 0-1.
__device__ float alpha_at(const float *alpha, int width, int height, float u, float v) {
    float fu = floorf(u), fv = floorf(v);
    int x0 = (int)fu, y0 = (int)fv;
    float ax = u - fu, ay = v - fv;
    float sum = 0.0f;
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            int px = x0 + dx, py = y0 + dy;
            if (px < 0 || py < 0 || px >= width || py >= height) {
                continue;
            }
            sum += (dx ? ax : 1.0f - ax) * (dy ? ay : 1.0f - ay) * alpha[(u64)py * width + px];
        }
    }
    return fminf(fmaxf(sum, 0.0f), 1.0f);
}

// Blends the pixel at (x, y) of an NV12 picture's luma towards `c`, RGB on
// a 0-255 scale, by `alpha`, in YUV, and adds what its chroma takes to the
// block's sums.
__device__ __forceinline__ void blend_pixel(unsigned char *picture, u64 pitch, int x, int y,
                                            const Mat34 &to_yuv, float3 c, float alpha,
                                            float &alpha_sum, float &u_sum, float &v_sum) {
    const float *m = to_yuv.m;
    float Y = m[0] * c.x + m[1] * c.y + m[2] * c.z + m[3];
    float U = m[4] * c.x + m[5] * c.y + m[6] * c.z + m[7];
    float V = m[8] * c.x + m[9] * c.y + m[10] * c.z + m[11];
    unsigned char *luma = picture + (u64)y * pitch + x;
    *luma = (unsigned char)rintf(clamp255(alpha * Y + (1.0f - alpha) * *luma));
    alpha_sum += alpha;
    u_sum += alpha * U;
    v_sum += alpha * V;
}

// Blends an NV12 block's chroma, at (x0, y0), towards its pixels' blended
// chroma, by their average alpha.
__device__ __forceinline__ void blend_chroma(unsigned char *picture, u64 pitch, u64 chroma,
                                             int x0, int y0, int pixels, float alpha_sum,
                                             float u_sum, float v_sum) {
    if (pixels == 0 || alpha_sum <= 0.0f) {
        return;
    }
    unsigned char *uv = picture + chroma + (u64)(y0 / 2) * pitch + x0;
    float a = alpha_sum / pixels;
    uv[0] = (unsigned char)rintf(clamp255(a * (u_sum / alpha_sum) + (1.0f - a) * uv[0]));
    uv[1] = (unsigned char)rintf(clamp255(a * (v_sum / alpha_sum) + (1.0f - a) * uv[1]));
}

// One thread a 2x2 block of an NV12 picture, from (x_start, y_start): each
// pixel the mask covers takes the tensor at `map` of it, by the cover and the
// opacity, in YUV, where a linear blend matches RGB's; the block's chroma
// takes its pixels' blended chroma, on average.
extern "C" __global__ void blend_nv12(unsigned char *picture, u64 pitch, u64 chroma,
                                      int width, int height, Mat34 to_yuv, Map map,
                                      const float *tensor, int size, float3 mean, float3 std,
                                      Mask mask, float opacity, int x_start, int y_start,
                                      int blocks_wide, int blocks_high) {
    int bx = blockIdx.x * blockDim.x + threadIdx.x;
    int by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= blocks_wide || by >= blocks_high) {
        return;
    }
    int x0 = x_start + 2 * bx, y0 = y_start + 2 * by;
    float alpha_sum = 0.0f, u_sum = 0.0f, v_sum = 0.0f;
    int pixels = 0;
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            int x = x0 + dx, y = y0 + dy;
            if (x >= width || y >= height) {
                continue;
            }
            pixels++;
            float u = map.m[0] * x + map.m[1] * y + map.m[2];
            float v = map.m[3] * x + map.m[4] * y + map.m[5];
            float alpha = cover(u, mask) * cover(v, mask) * opacity;
            if (alpha <= 0.0f) {
                continue;
            }
            float3 c = tensor_at(tensor, size, size, u, v, mean, std);
            blend_pixel(picture, pitch, x, y, to_yuv, c, alpha, alpha_sum, u_sum, v_sum);
        }
    }
    blend_chroma(picture, pitch, chroma, x0, y0, pixels, alpha_sum, u_sum, v_sum);
}

// One thread a 2x2 block of an NV12 picture: each pixel takes the tensor at
// `map` of it by the alpha plane's value there, in YUV as `blend_nv12` does.
// The tensor and its alpha plane are `tensor_width` by `tensor_height`.
extern "C" __global__ void composite_nv12(unsigned char *picture, u64 pitch, u64 chroma,
                                          int width, int height, Mat34 to_yuv, Map map,
                                          const float *tensor, const float *alpha,
                                          int tensor_width, int tensor_height, float3 mean,
                                          float3 std) {
    int bx = blockIdx.x * blockDim.x + threadIdx.x;
    int by = blockIdx.y * blockDim.y + threadIdx.y;
    int x0 = 2 * bx, y0 = 2 * by;
    if (x0 >= width || y0 >= height) {
        return;
    }
    float alpha_sum = 0.0f, u_sum = 0.0f, v_sum = 0.0f;
    int pixels = 0;
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            int x = x0 + dx, y = y0 + dy;
            if (x >= width || y >= height) {
                continue;
            }
            pixels++;
            float u = map.m[0] * x + map.m[1] * y + map.m[2];
            float v = map.m[3] * x + map.m[4] * y + map.m[5];
            float a = alpha_at(alpha, tensor_width, tensor_height, u, v);
            if (a <= 0.0f) {
                continue;
            }
            float3 c = tensor_at(tensor, tensor_width, tensor_height, u, v, mean, std);
            blend_pixel(picture, pitch, x, y, to_yuv, c, a, alpha_sum, u_sum, v_sum);
        }
    }
    blend_chroma(picture, pitch, chroma, x0, y0, pixels, alpha_sum, u_sum, v_sum);
}

// One thread a luma sample and the chroma sample at its place, if any: ten
// bits rounded to eight.
extern "C" __global__ void p010_to_nv12(const unsigned char *source, u64 source_pitch,
                                        u64 source_chroma, unsigned char *target,
                                        u64 target_pitch, u64 target_chroma, int width,
                                        int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int samples = (width + 1) & ~1;
    if (x >= samples || y >= height) {
        return;
    }
    if (x < width) {
        const unsigned short *luma =
            reinterpret_cast<const unsigned short *>(source + (u64)y * source_pitch);
        target[(u64)y * target_pitch + x] = (unsigned char)min((luma[x] + 128) >> 8, 255);
    }
    if (y < (height + 1) / 2) {
        const unsigned short *uv = reinterpret_cast<const unsigned short *>(
            source + source_chroma + (u64)y * source_pitch);
        target[target_chroma + (u64)y * target_pitch + x] =
            (unsigned char)min((uv[x] + 128) >> 8, 255);
    }
}
