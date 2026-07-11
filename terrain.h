#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <immintrin.h>

namespace terrain {

constexpr int kChunkSize = 62;
constexpr int kPaddedSize = 64;
constexpr int kPaddedArea = kPaddedSize * kPaddedSize;
constexpr int kPaddedVolume = kPaddedArea * kPaddedSize;

struct Chunk {
    std::vector<uint8_t> voxels = std::vector<uint8_t>(kPaddedVolume);
    std::array<uint64_t, kPaddedArea> opaque_mask{};
};

inline uint64_t build_y_column_avx2(const uint8_t* column)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(column));
    const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(column + 32));
    const uint32_t lo_air =
        (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(lo, zero));
    const uint32_t hi_air =
        (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(hi, zero));
    return (uint64_t)(lo_air ^ 0xffffffffu)
         | ((uint64_t)(hi_air ^ 0xffffffffu) << 32);
}

inline void build_opaque_mask(const uint8_t* voxels, uint64_t* opaque_mask)
{
    for (int x = 0; x < kPaddedSize; ++x) {
        for (int z = 0; z < kPaddedSize; ++z) {
            opaque_mask[z + x * kPaddedSize] =
                build_y_column_avx2(voxels + z * kPaddedSize + x * kPaddedArea);
        }
    }
}

inline int terrain_height(float h)
{
    const int height = (int)h;
    return std::max(1, std::min(kChunkSize - 1, height));
}

inline uint8_t terrain_material(int y, int height)
{
    if (y < height - 4)
        return 1;
    if (y < height - 1)
        return 2;
    return 3;
}

inline void fill_chunk(Chunk& chunk, int world_x, int world_z)
{
    std::fill(chunk.voxels.begin(), chunk.voxels.end(), uint8_t{0});

    for (int x = -1; x <= kChunkSize; ++x) {
        const float wx = (float)(world_x + x) * 0.04f;
        for (int z = -1; z <= kChunkSize; ++z) {
            const float wz = (float)(world_z + z) * 0.04f;
            const int height = terrain_height(
                14.0f
                + 8.0f * std::sin(wx) * std::cos(wz * 1.3f)
                + 4.0f * std::sin(wx * 2.3f + wz * 1.7f)
                + 2.0f * std::cos(wx * 3.7f - wz * 2.1f));

            for (int y = 0; y < height; ++y) {
                const size_t index = (size_t)(y + 1)
                    + (size_t)(z + 1) * kPaddedSize
                    + (size_t)(x + 1) * kPaddedArea;
                chunk.voxels[index] = terrain_material(y, height);
            }
        }
    }

    build_opaque_mask(chunk.voxels.data(), chunk.opaque_mask.data());
}

inline std::vector<Chunk> make_dataset(int grid_width, int grid_depth)
{
    const size_t chunk_count = (size_t)grid_width * (size_t)grid_depth;
    std::vector<Chunk> chunks(chunk_count);
    for (int z = 0; z < grid_depth; ++z) {
        for (int x = 0; x < grid_width; ++x) {
            fill_chunk(chunks[(size_t)z * grid_width + x],
                       x * kChunkSize, z * kChunkSize);
        }
    }
    return chunks;
}

} // namespace terrain
