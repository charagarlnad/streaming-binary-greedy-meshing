#ifndef SBGM_BENCHMARK_VALIDATOR_H
#define SBGM_BENCHMARK_VALIDATOR_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace validator {

constexpr int kChunkSize = 62;
constexpr int kPaddedSize = 64;
constexpr int kPaddedArea = kPaddedSize * kPaddedSize;

static inline size_t voxel_index(int x, int y, int z)
{
    return (size_t)(y + 1) + (size_t)(z + 1) * kPaddedSize
         + (size_t)(x + 1) * kPaddedArea;
}

// Canonical unit-face layout:
// axis X: u=Y, v=Z; axis Y: u=Z, v=X; axis Z: u=X, v=Y.
static uint64_t face_token(int axis, bool positive, int depth,
                           int u, int v, uint8_t material)
{
    return (uint64_t)u
         | ((uint64_t)v << 6)
         | ((uint64_t)depth << 12)
         | ((uint64_t)axis << 18)
         | ((uint64_t)positive << 20)
         | ((uint64_t)material << 21);
}

static void add_rect(std::vector<uint64_t>& faces, const char* source,
                     int axis, bool positive, int depth,
                     int u, int v, int du, int dv, uint8_t material)
{
    if (axis < 0 || axis > 2 || depth < 0 || depth >= kChunkSize
        || u < 0 || v < 0 || du <= 0 || dv <= 0
        || u + du > kChunkSize || v + dv > kChunkSize || material == 0) {
        throw std::runtime_error(std::string(source) + " emitted an invalid quad");
    }

    for (int b = 0; b < dv; ++b)
        for (int a = 0; a < du; ++a)
            faces.push_back(face_token(axis, positive, depth, u + a, v + b, material));
}

static std::vector<uint64_t> expected_faces(const uint8_t* voxels)
{
    std::vector<uint64_t> faces;
    faces.reserve(32 * 1024);

    static constexpr int dx[6] = {-1, +1, 0, 0, 0, 0};
    static constexpr int dy[6] = {0, 0, -1, +1, 0, 0};
    static constexpr int dz[6] = {0, 0, 0, 0, -1, +1};

    for (int x = 0; x < kChunkSize; ++x) {
        for (int z = 0; z < kChunkSize; ++z) {
            for (int y = 0; y < kChunkSize; ++y) {
                const uint8_t material = voxels[voxel_index(x, y, z)];
                if (material == 0)
                    continue;

                for (int direction = 0; direction < 6; ++direction) {
                    const size_t neighbor = voxel_index(
                        x + dx[direction], y + dy[direction], z + dz[direction]);
                    if (voxels[neighbor] != 0)
                        continue;

                    const int axis = direction / 2;
                    const bool positive = (direction & 1) != 0;
                    const int depth = axis == 0 ? x : (axis == 1 ? y : z);
                    const int u = axis == 0 ? y : (axis == 1 ? z : x);
                    const int v = axis == 0 ? z : (axis == 1 ? x : y);
                    faces.push_back(face_token(axis, positive, depth, u, v, material));
                }
            }
        }
    }

    std::sort(faces.begin(), faces.end());
    return faces;
}

static std::vector<uint64_t> reference_faces(const MeshData& mesh_data,
                                             const std::vector<uint64_t>& vertices)
{
    std::vector<uint64_t> faces;
    faces.reserve(32 * 1024);

    for (int face = 0; face < 6; ++face) {
        const int begin = mesh_data.faceVertexBegin[face];
        const int length = mesh_data.faceVertexLength[face];
        for (int i = 0; i < length; ++i) {
            const uint64_t q = vertices[(size_t)begin + (size_t)i];
            const int a = (int)(q & 63);
            const int b = (int)((q >> 6) & 63);
            const int c = (int)((q >> 12) & 63);
            const int w = (int)((q >> 18) & 63);
            const int h = (int)((q >> 24) & 255);
            const uint8_t material = (uint8_t)(q >> 32);

            if (face == 0)
                add_rect(faces, "reference", 0, true, b - 1, c, a, h, w, material);
            else if (face == 1)
                add_rect(faces, "reference", 0, false, b, c, a - w, h, w, material);
            else if (face == 2)
                add_rect(faces, "reference", 2, true, a - 1, b - w, c, w, h, material);
            else if (face == 3)
                add_rect(faces, "reference", 2, false, a, b, c, w, h, material);
            else if (face == 4)
                add_rect(faces, "reference", 1, true, c - 1, a - w, b, w, h, material);
            else
                add_rect(faces, "reference", 1, false, c, a, b, w, h, material);
        }
    }

    std::sort(faces.begin(), faces.end());
    return faces;
}

static std::vector<uint64_t> sbgm_faces(const sbgm::MeshData& mesh_data)
{
    std::vector<uint64_t> faces;
    faces.reserve(32 * 1024);

    for (int face = 0; face < 6; ++face) {
        for (size_t i = 0; i < mesh_data.face_vertex_counts[face]; ++i) {
            const uint64_t q = mesh_data.vertices[face][i];
            const int a = (int)(q & 63);
            const int b = (int)((q >> 6) & 63);
            const int c = (int)((q >> 12) & 63);
            const int w = (int)((q >> 18) & 63);
            const int h = (int)((q >> 24) & 255);
            const uint8_t material = (uint8_t)(q >> 32);

            if (face == 0)
                add_rect(faces, "sbgm", 0, true, b - 1, c, a, h, w, material);
            else if (face == 1)
                add_rect(faces, "sbgm", 0, false, b, c, a - w, h, w, material);
            else if (face == 2)
                add_rect(faces, "sbgm", 2, true, a - 1, b - w, c, w, h, material);
            else if (face == 3)
                add_rect(faces, "sbgm", 2, false, a, b, c, w, h, material);
            else if (face == 4)
                add_rect(faces, "sbgm", 1, true, c - 1, a - w, b, w, h, material);
            else
                add_rect(faces, "sbgm", 1, false, c, a, b, w, h, material);
        }
    }

    std::sort(faces.begin(), faces.end());
    return faces;
}

static void require_equal(const std::vector<uint64_t>& actual,
                          const std::vector<uint64_t>& expected,
                          const char* name, size_t chunk_index)
{
    if (actual == expected)
        return;

    size_t mismatch = 0;
    while (mismatch < actual.size() && mismatch < expected.size()
           && actual[mismatch] == expected[mismatch])
        ++mismatch;

    const uint64_t actual_value = mismatch < actual.size() ? actual[mismatch] : ~0ull;
    const uint64_t expected_value = mismatch < expected.size() ? expected[mismatch] : ~0ull;
    auto field = [](uint64_t value, int shift, uint64_t mask) {
        return (unsigned long long)((value >> shift) & mask);
    };
    char message[512];
    std::snprintf(message, sizeof(message),
                  "%s equivalence failed on chunk %zu (unit faces %zu vs %zu, first mismatch %zu; "
                  "actual axis/sign/depth/u/v/mat=%llu/%llu/%llu/%llu/%llu/%llu, "
                  "expected=%llu/%llu/%llu/%llu/%llu/%llu)",
                  name, chunk_index, actual.size(), expected.size(), mismatch,
                  field(actual_value, 18, 3), field(actual_value, 20, 1),
                  field(actual_value, 12, 63), field(actual_value, 0, 63),
                  field(actual_value, 6, 63), field(actual_value, 21, 255),
                  field(expected_value, 18, 3), field(expected_value, 20, 1),
                  field(expected_value, 12, 63), field(expected_value, 0, 63),
                  field(expected_value, 6, 63), field(expected_value, 21, 255));
    throw std::runtime_error(message);
}

static void validate(const uint8_t* voxels,
                     const MeshData& reference_mesh,
                     const std::vector<uint64_t>& reference_vertices,
                     const sbgm::MeshData& sbgm_mesh,
                     size_t chunk_index)
{
    const std::vector<uint64_t> expected = expected_faces(voxels);
    const std::vector<uint64_t> reference =
        reference_faces(reference_mesh, reference_vertices);
    const std::vector<uint64_t> optimized = sbgm_faces(sbgm_mesh);
    require_equal(reference, expected, "reference", chunk_index);
    require_equal(optimized, expected, "sbgm", chunk_index);
    require_equal(optimized, reference, "cross-mesher", chunk_index);
}

} // namespace validator

#endif
