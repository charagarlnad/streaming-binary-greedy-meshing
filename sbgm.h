// Define SBGM_IMPLEMENTATION in exactly one source file before including this
// header. Other translation units can include it normally.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sbgm {

constexpr int CS = 62;
constexpr int CS_P = CS + 2;
constexpr int CS_P2 = CS_P * CS_P;
constexpr int CS_P3 = CS_P * CS_P * CS_P;
constexpr uint64_t P_MASK = ~(1ull << 63 | 1ull);

struct MeshData {
    std::array<uint8_t, CS_P> forward_merged{};
    std::array<uint8_t, CS_P> pos_forward_merged{};
    std::array<uint8_t, CS_P2> y_right_merged{};
    std::array<uint8_t, 64> cache_pad0{};
    std::array<uint8_t, CS_P2> y_pos_right_merged{};
    std::array<uint8_t, 64> cache_pad1{};
    std::array<uint8_t, CS_P2> z_forward_merged{};
    std::array<uint8_t, 64> cache_pad2{};
    std::array<uint8_t, CS_P2> z_pos_forward_merged{};

    std::array<std::vector<uint64_t>, 6> vertices;
    std::array<size_t, 6> face_vertex_counts{};
    size_t vertex_count = 0;
};

size_t mesh(const uint8_t* voxels, const uint64_t* opaque_mask, MeshData& md);

} // namespace sbgm

#ifdef SBGM_IMPLEMENTATION

#include <immintrin.h>

namespace sbgm {

static constexpr size_t MERGED_FORWARD = 0;
static constexpr size_t MERGED_POS_FORWARD = MERGED_FORWARD + CS_P;
static constexpr size_t MERGED_Y_RIGHT = MERGED_POS_FORWARD + CS_P;
static constexpr size_t MERGED_Y_POS_RIGHT = MERGED_Y_RIGHT + CS_P2 + 64;
static constexpr size_t MERGED_Z_FORWARD = MERGED_Y_POS_RIGHT + CS_P2 + 64;
static constexpr size_t MERGED_Z_POS_FORWARD = MERGED_Z_FORWARD + CS_P2 + 64;

static_assert(offsetof(MeshData, pos_forward_merged) - offsetof(MeshData, forward_merged) == MERGED_POS_FORWARD);
static_assert(offsetof(MeshData, y_right_merged) - offsetof(MeshData, forward_merged) == MERGED_Y_RIGHT);
static_assert(offsetof(MeshData, y_pos_right_merged) - offsetof(MeshData, forward_merged) == MERGED_Y_POS_RIGHT);
static_assert(offsetof(MeshData, z_forward_merged) - offsetof(MeshData, forward_merged) == MERGED_Z_FORWARD);
static_assert(offsetof(MeshData, z_pos_forward_merged) - offsetof(MeshData, forward_merged) == MERGED_Z_POS_FORWARD);

static inline uint64_t column_mask(const uint64_t* opaque, size_t x, size_t z)
{
    return opaque[z + x * CS_P];
}

static inline uint64_t get_quad(uint64_t x, uint64_t y, uint64_t z,
                                uint64_t w, uint64_t h, uint64_t type)
{
    return (type << 32) | (h << 24) | (w << 18) | (z << 12) | (y << 6) | x;
}

static inline uint64_t* mesh_x_bits(const uint8_t* __restrict col,
                                    int sign,
                                    size_t x,
                                    size_t z,
                                    uint64_t bits_here,
                                    uint64_t bits_next,
                                    uint8_t* __restrict forward_merged,
                                    uint64_t* __restrict out)
{
    while (bits_here) {
        const uint64_t y = _tzcnt_u64(bits_here);
        const uint64_t y_mask = _blsi_u64(bits_here);
        const uint8_t material = col[y];
        uint8_t& forward_span = forward_merged[y];

        if ((bits_next & y_mask) != 0ull &&
            material == col[y + CS_P]) {
            forward_span++;
            bits_here &= ~y_mask;
            continue;
        }

        const uint64_t height_bits = (bits_here & ~bits_next) >> y;
        const uint64_t max_height = _tzcnt_u64(~height_bits);
        size_t height = 1;
        while (height < max_height) {
            const size_t next_y = y + height;
            if (forward_span != forward_merged[next_y])
                break;
            if (material != col[next_y])
                break;

            forward_merged[next_y] = 0;
            height++;
        }

        const uint64_t quad_mask = _bzhi_u64(~0ull, (unsigned)height) << y;
        bits_here &= ~quad_mask;

        const size_t width = (size_t)forward_span + 1;
        const size_t start_z = z - (size_t)forward_span;
        forward_span = 0;

        if (sign > 0)
            *out++ = get_quad(start_z - 1, x, y - 1, width, height, material);
        else
            *out++ = get_quad(start_z - 1 + width, x - 1, y - 1,
                              width, height, material);
    }

    return out;
}

static inline uint64_t* mesh_z_bits(const uint8_t* __restrict col,
                                    int sign,
                                    size_t z,
                                    size_t x,
                                    uint64_t bits_here,
                                    uint64_t bits_next,
                                    uint8_t* __restrict forward_merged,
                                    uint64_t* __restrict out)
{
    while (bits_here) {
        const uint64_t y = _tzcnt_u64(bits_here);
        const uint64_t y_mask = _blsi_u64(bits_here);
        const uint8_t material = col[y];
        uint8_t& forward_span = forward_merged[y];

        if ((bits_next & y_mask) != 0ull &&
            material == col[y + CS_P2]) {
            forward_span++;
            bits_here &= ~y_mask;
            continue;
        }

        const uint64_t height_bits = (bits_here & ~bits_next) >> y;
        const uint64_t max_height = _tzcnt_u64(~height_bits);
        size_t height = 1;
        while (height < max_height) {
            const size_t next_y = y + height;
            if (forward_span != forward_merged[next_y])
                break;
            if (material != col[next_y])
                break;

            forward_merged[next_y] = 0;
            height++;
        }

        const uint64_t quad_mask = _bzhi_u64(~0ull, (unsigned)height) << y;
        bits_here &= ~quad_mask;

        const size_t width = (size_t)forward_span + 1;
        const size_t start_x = x - (size_t)forward_span;
        forward_span = 0;

        if (sign > 0)
            *out++ = get_quad(z, start_x - 1 + width, y - 1,
                              width, height, material);
        else
            *out++ = get_quad(z - 1, start_x - 1, y - 1,
                              width, height, material);
    }

    return out;
}

struct FaceSlice {
    uint64_t x_neg[CS_P];
    uint64_t x_pos[CS_P];
    uint64_t z_neg[CS_P];
    uint64_t z_pos[CS_P];
    uint64_t y_neg[CS_P];
    uint64_t y_pos[CS_P];
    uint8_t y_neg_span[CS_P2];
    uint8_t y_pos_span[CS_P2];
};

static inline void build_y_face_column(const uint8_t* __restrict col,
                                              size_t span_base,
                                              uint64_t neg_current,
                                              uint64_t pos_current,
                                              uint64_t neg_next,
                                              uint64_t pos_next,
                                              uint8_t* __restrict neg_forward,
                                              uint8_t* __restrict pos_forward,
                                              uint64_t* __restrict neg_end,
                                              uint64_t* __restrict pos_end,
                                              uint8_t* __restrict neg_span_end,
                                              uint8_t* __restrict pos_span_end)
{
    uint64_t neg_bits = neg_current;
    uint64_t neg_terminal = neg_current;
    while (neg_bits) {
        const uint64_t y = _tzcnt_u64(neg_bits);
        const uint64_t y_mask = _blsi_u64(neg_bits);
        neg_bits &= neg_bits - 1;

        const uint8_t material = col[y];
        if ((neg_next & y_mask) != 0ull &&
            material == col[y + CS_P]) {
            neg_forward[y]++;
            neg_terminal &= ~y_mask;
        } else {
            neg_span_end[span_base + y] = neg_forward[y];
            neg_forward[y] = 0;
        }
    }

    uint64_t pos_bits = pos_current;
    uint64_t pos_terminal = pos_current;
    while (pos_bits) {
        const uint64_t y = _tzcnt_u64(pos_bits);
        const uint64_t y_mask = _blsi_u64(pos_bits);
        pos_bits &= pos_bits - 1;

        const uint8_t material = col[y];
        if ((pos_next & y_mask) != 0ull &&
            material == col[y + CS_P]) {
            pos_forward[y]++;
            pos_terminal &= ~y_mask;
        } else {
            pos_span_end[span_base + y] = pos_forward[y];
            pos_forward[y] = 0;
        }
    }

    *neg_end = neg_terminal;
    *pos_end = pos_terminal;
}

static inline void build_y_face_slice(const uint8_t* __restrict voxels,
                                      const uint64_t* __restrict opaque,
                                      size_t x,
                                      uint64_t* __restrict neg_end,
                                      uint64_t* __restrict pos_end,
                                      uint8_t* __restrict neg_span_end,
                                      uint8_t* __restrict pos_span_end,
                                      uint64_t* __restrict z_neg,
                                      uint64_t* __restrict z_pos)
{
    uint8_t neg_forward[CS_P] = {};
    uint8_t pos_forward[CS_P] = {};

    uint64_t prev_occ = column_mask(opaque, x, 0);
    uint64_t current_occ = column_mask(opaque, x, 1);
    uint64_t column_bits = current_occ & P_MASK;
    uint64_t neg_current = column_bits & ~(current_occ << 1);
    uint64_t pos_current = column_bits & ~(current_occ >> 1);
    const uint8_t* col = voxels + x * CS_P2 + CS_P;

    for (size_t z = 1; z < CS; z++) {
        const uint64_t next_occ = column_mask(opaque, x, z + 1);
        const uint64_t next_bits = next_occ & P_MASK;
        const uint64_t neg_next = next_bits & ~(next_occ << 1);
        const uint64_t pos_next = next_bits & ~(next_occ >> 1);
        z_neg[z] = column_bits & ~prev_occ;
        z_pos[z] = column_bits & ~next_occ;
        build_y_face_column(col, z * CS_P,
                            neg_current, pos_current, neg_next, pos_next,
                            neg_forward, pos_forward, neg_end + z, pos_end + z,
                            neg_span_end, pos_span_end);

        prev_occ = current_occ;
        current_occ = next_occ;
        column_bits = next_bits;
        neg_current = neg_next;
        pos_current = pos_next;
        col += CS_P;
    }

    // z = 62: the +Z neighbor is padding, so y spans must terminate here.
    z_neg[CS] = column_bits & ~prev_occ;
    z_pos[CS] = column_bits & ~column_mask(opaque, x, CS + 1);
    build_y_face_column(col, (size_t)CS * CS_P,
                        neg_current, pos_current, 0, 0,
                        neg_forward, pos_forward, neg_end + CS, pos_end + CS,
                        neg_span_end, pos_span_end);
}

static inline void build_face_slice(const uint8_t* __restrict voxels,
                                    const uint64_t* __restrict opaque,
                                    size_t x,
                                    FaceSlice& slice)
{
    // Padding rows make every interior slice a middle slice.
    const uint64_t* left = opaque + (x - 1) * CS_P;
    const uint64_t* mid = opaque + x * CS_P;
    const uint64_t* right = opaque + (x + 1) * CS_P;
    const __m256i p_mask = _mm256_set1_epi64x((long long)P_MASK);
    for (size_t z = 0; z < CS_P; z += 4) {
        const __m256i occ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mid + z));
        const __m256i column_bits = _mm256_and_si256(occ, p_mask);
        const __m256i left_occ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(left + z));
        const __m256i right_occ = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(right + z));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(slice.x_neg + z),
                            _mm256_andnot_si256(left_occ, column_bits));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(slice.x_pos + z),
                            _mm256_andnot_si256(right_occ, column_bits));
    }
    // z = 63 sentinel stops forward merges at the last interior column.
    slice.x_neg[CS + 1] = 0;
    slice.x_pos[CS + 1] = 0;

    build_y_face_slice(voxels, opaque, x,
                       slice.y_neg, slice.y_pos,
                       slice.y_neg_span, slice.y_pos_span,
                       slice.z_neg, slice.z_pos);
}

static inline uint64_t* mesh_y_end_bits_x_major(const uint8_t* __restrict col,
                                                int sign,
                                                size_t x,
                                                size_t z,
                                                uint64_t bits_here,
                                                uint64_t bits_right,
                                                const uint8_t* __restrict span_here,
                                                const uint8_t* __restrict span_right,
                                                uint8_t* __restrict right_merged,
                                                uint64_t* __restrict out)
{
    while (bits_here) {
        const uint64_t y = _tzcnt_u64(bits_here);
        const uint64_t y_mask = 1ull << y;
        bits_here &= bits_here - 1;

        const uint8_t material = col[y];
        const uint8_t forward_span = span_here[y];
        uint8_t& right_span = right_merged[y];

        if ((bits_right & y_mask) != 0ull &&
            forward_span == span_right[y] &&
            material == col[y + CS_P2]) {
            right_span++;
            continue;
        }

        const size_t start_z = z - (size_t)forward_span;
        const size_t start_x = x - (size_t)right_span;
        const size_t length_z = (size_t)forward_span + 1;
        const size_t width_x = (size_t)right_span + 1;
        right_span = 0;

        if (sign > 0)
            *out++ = get_quad(start_z - 1 + length_z, start_x - 1, y,
                              length_z, width_x, material);
        else
            *out++ = get_quad(start_z - 1, start_x - 1, y - 1,
                              length_z, width_x, material);
    }

    return out;
}

static void mesh_face_columns_all_x_slices(const uint8_t* __restrict voxels,
                                           const uint64_t* __restrict opaque,
                                           MeshData& md,
                                           uint64_t* __restrict outputs[6])
{
    FaceSlice slices[2];
    const FaceSlice zero_slice = {};
    FaceSlice* current = &slices[0];
    FaceSlice* next = &slices[1];
    build_face_slice(voxels, opaque, 1, *current);
    build_face_slice(voxels, opaque, 2, *next);

    uint8_t* const merged = md.forward_merged.data();

    for (size_t x = 1; x <= CS; x++) {
        const FaceSlice* right = (x < CS) ? next : &zero_slice;
        const uint8_t* slice_voxels = voxels + x * CS_P2;
        for (size_t z = 1; z <= CS; z++) {
            const uint8_t* col = slice_voxels + z * CS_P;
            const size_t span_base = z * CS_P;

            const uint64_t x_neg_here = current->x_neg[z];
            const uint64_t x_pos_here = current->x_pos[z];
            if (x_neg_here)
                outputs[1] = mesh_x_bits(col, -1, x, z, x_neg_here, current->x_neg[z + 1],
                                         merged + MERGED_FORWARD, outputs[1]);
            if (x_pos_here)
                outputs[0] = mesh_x_bits(col, +1, x, z, x_pos_here, current->x_pos[z + 1],
                                         merged + MERGED_POS_FORWARD, outputs[0]);

            const uint64_t y_neg_here = current->y_neg[z];
            if (y_neg_here)
                outputs[5] = mesh_y_end_bits_x_major(
                    col, -1, x, z, y_neg_here, right->y_neg[z],
                    current->y_neg_span + span_base,
                    right->y_neg_span + span_base,
                    merged + MERGED_Y_RIGHT + span_base, outputs[5]);

            const uint64_t y_pos_here = current->y_pos[z];
            if (y_pos_here)
                outputs[4] = mesh_y_end_bits_x_major(
                    col, +1, x, z, y_pos_here, right->y_pos[z],
                    current->y_pos_span + span_base,
                    right->y_pos_span + span_base,
                    merged + MERGED_Y_POS_RIGHT + span_base, outputs[4]);

            const uint64_t z_neg_here = current->z_neg[z];
            const uint64_t z_pos_here = current->z_pos[z];
            if (z_neg_here)
                outputs[3] = mesh_z_bits(col, -1, z, x, z_neg_here,
                                         right->z_neg[z],
                                         merged + MERGED_Z_FORWARD + span_base, outputs[3]);
            if (z_pos_here)
                outputs[2] = mesh_z_bits(col, +1, z, x, z_pos_here,
                                         right->z_pos[z],
                                         merged + MERGED_Z_POS_FORWARD + span_base, outputs[2]);
        }

        FaceSlice* tmp = current;
        current = next;
        next = tmp;
        if (x + 2 <= CS)
            build_face_slice(voxels, opaque, x + 2, *next);
    }

}

size_t mesh(const uint8_t* voxels, const uint64_t* opaque_mask, MeshData& md)
{
    static constexpr size_t MAX_FACE_QUADS = (size_t)CS * CS * CS;
    uint64_t* outputs[6];
    uint64_t* begins[6];
    for (size_t face = 0; face < 6; ++face) {
        if (md.vertices[face].size() < MAX_FACE_QUADS)
            md.vertices[face].resize(MAX_FACE_QUADS);
        begins[face] = md.vertices[face].data();
        outputs[face] = begins[face];
    }

    mesh_face_columns_all_x_slices(voxels, opaque_mask, md, outputs);

    md.vertex_count = 0;
    for (size_t face = 0; face < 6; ++face) {
        md.face_vertex_counts[face] = (size_t)(outputs[face] - begins[face]);
        md.vertex_count += md.face_vertex_counts[face];
    }
    return md.vertex_count;
}

} // namespace sbgm

#endif // SBGM_IMPLEMENTATION
