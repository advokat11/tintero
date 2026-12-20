#pragma once

// Lossless tiles for the mixed low-bit GGUFs (IQ3_S, Q5_K, Q6_K) next to Meta's Q4_K.
// Like PackedTile, each one holds 16 rows by 256 columns in exactly the bytes of the GGUF
// blocks, so weights are repacked in place. Included by mma.cuh on CUDA only.

#include "../qwen4/iq_lowbit.cuh"

namespace glimmer {

template <int Type> struct Tile;
template <> struct alignas(16) Tile<21> {
    uint4 grid[2][32], signs[32];
    uint32_t high[32], scales[16];
    half d[16];
};
template <> struct alignas(16) Tile<13> {
    uint4 lo[4][32], hi[32], header[16];
};
template <> struct alignas(16) Tile<14> {
    uint4 lo[2][2][32], hi[2][32], scales[16];
    half d[16];
};
static_assert(sizeof(Tile<21>) == 16 * 110 && sizeof(Tile<13>) == 16 * 176 && sizeof(Tile<14>) == 16 * 210);

template <int Type> __global__ void pack_tile(const uint8_t* src, Tile<Type>* dst, int blocks) {
    using qwen4::iq_lowbit::u16_at;
    using qwen4::iq_lowbit::u32_at;
    const int lane = threadIdx.x, p = lane % 4;
    constexpr size_t bytes = sizeof(Tile<Type>) / 16;
    auto row = [&](int r) {
        return src + ((size_t(blockIdx.x) / blocks * 16 + r) * blocks + blockIdx.x % blocks) * bytes;
    };
    const uint8_t* rows[2] = {row(lane / 4), row(lane / 4 + 8)};
    // The four registers of one A fragment: two rows, then the same rows 16 columns later.
    auto words = [&](int at) {
        at += 4 * p;
        return make_uint4(u32_at(rows[0] + at), u32_at(rows[1] + at), u32_at(rows[0] + at + 16),
                          u32_at(rows[1] + at + 16));
    };
    auto load = [](const uint8_t* s) { return make_uint4(u32_at(s), u32_at(s + 4), u32_at(s + 8), u32_at(s + 12)); };
    auto& tile = dst[blockIdx.x];
    if constexpr (Type == 13) {
        for (int c = 0; c < 4; ++c) tile.lo[c][lane] = words(48 + 32 * c);
        tile.hi[lane] = words(16);
        if (lane < 16) tile.header[lane] = load(row(lane));
    } else if constexpr (Type == 14) {
        for (int h = 0; h < 2; ++h) {
            for (int g = 0; g < 2; ++g) tile.lo[h][g][lane] = words(64 * h + 32 * g);
            tile.hi[h][lane] = words(128 + 32 * h);
        }
        if (lane < 16) {
            tile.scales[lane] = load(row(lane) + 192);
            tile.d[lane] = __ushort_as_half(u16_at(row(lane) + 208));
        }
    } else {
        uint32_t grid[8] = {}, signs[4] = {}, high = 0;
        for (int j = 0; j < 8; ++j)
            for (int c = 0; c < 4; ++c) {
                const uint8_t* b = rows[c % 2];
                const int i = p + c / 2 * 4;
                grid[j] |= uint32_t(b[2 + 8 * j + i]) << (8 * c);
                high |= uint32_t(b[66 + j] >> i & 1) << (4 * j + c);
                signs[j / 2] |= uint32_t(b[74 + 4 * j + i / 2] >> (4 * (i % 2)) & 15) << (16 * (j % 2) + 4 * c);
            }
        tile.grid[0][lane] = make_uint4(grid[0], grid[1], grid[2], grid[3]);
        tile.grid[1][lane] = make_uint4(grid[4], grid[5], grid[6], grid[7]);
        tile.signs[lane] = make_uint4(signs[0], signs[1], signs[2], signs[3]);
        tile.high[lane] = high;
        if (lane < 16) {
            tile.scales[lane] = u32_at(row(lane) + 106);
            tile.d[lane] = __ushort_as_half(u16_at(row(lane)));
        }
    }
}

template <int I> __device__ __forceinline__ uint32_t word(uint4 v) {
    return I == 0 ? v.x : I == 1 ? v.y : I == 2 ? v.z : v.w;
}

// Accumulate 256 columns of one tile in the same order as the Q4_K path.
template <int N, int Type>
__device__ __forceinline__ void accumulate_tile(float (&sum)[N > 8 ? N / 8 : 1][4], const Tile<Type>& tile,
                                                const int8_t* x, const Scale<N>* ds, int k, int b, int lane) {
    const int rows[2] = {lane / 4, lane / 4 + 8};
    auto groups = [&]<int... J>(std::integer_sequence<int, J...>, auto&& step) {
        (step.template operator()<J>(), ...);
    };
    constexpr auto all = std::make_integer_sequence<int, 8>{};
    if constexpr (Type == 13) {
        const uint4 lo[] = {stream(&tile.lo[0][lane]), stream(&tile.lo[1][lane]), stream(&tile.lo[2][lane]),
                            stream(&tile.lo[3][lane])};
        const uint4 hi = stream(&tile.hi[lane]);
        const uint4 header[] = {stream(&tile.header[rows[0]]), stream(&tile.header[rows[1]])};
        groups(all, [&]<int J>() {
            auto bits = [&](uint32_t l, uint32_t h) {
                return (l >> (4 * (J % 2)) & 0x0f0f0f0f) | ((h >> J & 0x01010101) << 4);
            };
            const uint4 l = lo[J / 2];
            const uint32_t a[] = {bits(l.x, hi.x), bits(l.y, hi.y), bits(l.z, hi.z), bits(l.w, hi.w)};
            const float2 s[] = {factors<J>(header[0]), factors<J>(header[1])};
            accumulate_words<N, J>(sum, a, s, x, ds, k, b, lane);
        });
    } else if constexpr (Type == 14) {
        const uint4 lo[2][2] = {{stream(&tile.lo[0][0][lane]), stream(&tile.lo[0][1][lane])},
                                {stream(&tile.lo[1][0][lane]), stream(&tile.lo[1][1][lane])}};
        const uint4 hi[] = {stream(&tile.hi[0][lane]), stream(&tile.hi[1][lane])};
        const uint4 scales[] = {stream(&tile.scales[rows[0]]), stream(&tile.scales[rows[1]])};
        const float d[] = {__half2float(tile.d[rows[0]]), __half2float(tile.d[rows[1]])};
        groups(all, [&]<int J>() {
            // Subtract 32 per byte without borrows to get signed weights.
            auto bits = [&](uint32_t l, uint32_t h) {
                const uint32_t q = (l >> (4 * (J % 4 / 2)) & 0x0f0f0f0f) | ((h >> (2 * (J % 4)) & 0x03030303) << 4);
                return ((q | 0x80808080) - 0x20202020) ^ 0x80808080;
            };
            const uint4 l = lo[J / 4][J % 2], h = hi[J / 4];
            // Q6_K scales cover 16 columns, half of an MMA fragment.
            auto half_group = [&]<int H>() {
                uint32_t a[4] = {};
                if constexpr (H) {
                    a[2] = bits(l.z, h.z);
                    a[3] = bits(l.w, h.w);
                } else {
                    a[0] = bits(l.x, h.x);
                    a[1] = bits(l.y, h.y);
                }
                constexpr int i = 2 * J + H;
                float2 s[2];
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    s[r] = make_float2(d[r] * int8_t(word<i / 4>(scales[r]) >> (8 * (i % 4))), 0.f);
                accumulate_words<N, J>(sum, a, s, x, ds, k, b, lane);
            };
            half_group.template operator()<0>();
            half_group.template operator()<1>();
        });
    } else {
        const uint4 grid[] = {stream(&tile.grid[0][lane]), stream(&tile.grid[1][lane])};
        const uint4 signs = stream(&tile.signs[lane]);
        const uint32_t high = tile.high[lane];
        const uint32_t scales[] = {tile.scales[rows[0]], tile.scales[rows[1]]};
        const float d[] = {__half2float(tile.d[rows[0]]), __half2float(tile.d[rows[1]])};
        groups(all, [&]<int J>() {
            const uint32_t index = word<J % 4>(grid[J / 4]), sign = word<J / 2>(signs) >> (16 * (J % 2));
            uint32_t a[4];
            // Every weight is an odd number from -15 to 15. Store it as 2q - 15
            // with q in 0..15, where flipping q's four bits flips the sign.
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t g =
                    __ldg(qwen4::iq_lowbit::d_iq3s_grid + ((index >> (8 * c) & 255) | ((high >> (4 * J + c) & 1) << 8)));
                const uint32_t flip = ((sign >> (4 * c) & 15) * 0x00204081 & 0x01010101) * 15;
                a[c] = ((g >> 1 & 0x07070707) | 0x08080808) ^ flip;
            }
            float2 s[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float scale = d[r] * float(1 + 2 * (scales[r] >> (4 * J) & 15));
                s[r] = make_float2(2.f * scale, 15.f * scale);
            }
            accumulate_words<N, J>(sum, a, s, x, ds, k, b, lane);
        });
    }
}

__global__ void embed_iq3_s(const uint8_t* weights, const int* ids, float* x) {
    using namespace qwen4::iq_lowbit;
    const int lane = threadIdx.x, j = lane / 4;
    const auto* b = weights + (size_t(ids[blockIdx.y]) * (width / 256) + blockIdx.x) * 110;
    const uint32_t g = __ldg(d_iq3s_grid + (b[2 + j] | ((b[66 + j / 8] >> (j % 8) & 1) << 8)));
    const float scale = half_bits_to_float(u16_at(b)) * (1 + 2 * (b[106 + lane / 64] >> (4 * (lane / 32 % 2)) & 15));
    const float value = scale * (g >> (8 * (lane % 4)) & 255);
    x[blockIdx.y * width + blockIdx.x * 256 + lane] = b[74 + lane / 8] >> (lane % 8) & 1 ? -value : value;
}

} // namespace glimmer
