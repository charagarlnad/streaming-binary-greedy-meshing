#ifdef _MSC_VER
#include <intrin.h>
#endif

#define BM_IMPLEMENTATION
#include "mesher.h"

#define SBGM_IMPLEMENTATION
#include "sbgm.h"

#include "terrain.h"
#include "validator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using terrain::Chunk;

constexpr size_t kMaxQuads =
    (size_t)terrain::kChunkSize * terrain::kChunkSize * terrain::kChunkSize * 6;

struct ReferenceScratch {
    std::array<uint64_t, terrain::kChunkSize * terrain::kChunkSize * 6> face_masks{};
    std::array<uint8_t, terrain::kChunkSize * terrain::kChunkSize> forward_merged{};
    std::array<uint8_t, terrain::kChunkSize> right_merged{};
    std::vector<uint64_t> vertices = std::vector<uint64_t>(kMaxQuads);
    MeshData mesh_data{};

    ReferenceScratch()
    {
        mesh_data.faceMasks = face_masks.data();
        mesh_data.forwardMerged = forward_merged.data();
        mesh_data.rightMerged = right_merged.data();
        mesh_data.vertices = &vertices;
        mesh_data.maxVertices = (int)vertices.size();
    }

    size_t run(const Chunk& chunk)
    {
        mesh_data.opaqueMask = const_cast<uint64_t*>(chunk.opaque_mask.data());
        ::mesh(chunk.voxels.data(), mesh_data);

        size_t count = 0;
        for (int face = 0; face < 6; ++face)
            count += (size_t)mesh_data.faceVertexLength[face];
        return count;
    }
};

struct Stats {
    double mean_us;
    double median_us;
    double min_us;
    double max_us;
};

static Stats summarize(std::vector<double> values)
{
    const double total = std::accumulate(values.begin(), values.end(), 0.0);
    std::sort(values.begin(), values.end());
    return {
        total / (double)values.size(),
        values[values.size() / 2],
        values.front(),
        values.back(),
    };
}

template <typename MeshChunk>
static double measure_batch_us(const std::vector<Chunk>& chunks,
                               MeshChunk&& mesh_chunk,
                               volatile uint64_t& result_sink)
{
    uint64_t batch_quads = 0;
    const auto begin = Clock::now();
    for (const Chunk& chunk : chunks)
        batch_quads += mesh_chunk(chunk);
    const double elapsed =
        std::chrono::duration<double, std::micro>(Clock::now() - begin).count();

    result_sink = result_sink + batch_quads;
    return elapsed / (double)chunks.size();
}

struct Options {
    int grid_w = 64;
    int grid_d = 64;
    int iterations = 8;
};

struct ValidationResult {
    uint64_t reference_quads = 0;
    uint64_t sbgm_quads = 0;
};

struct BenchmarkResult {
    Stats reference;
    Stats sbgm;
};

static Options parse_options(int argc, char** argv)
{
    Options options;
    if (argc > 1)
        options.grid_w = std::max(1, std::atoi(argv[1]));
    if (argc > 2)
        options.grid_d = std::max(1, std::atoi(argv[2]));
    if (argc > 3)
        options.iterations = std::max(1, std::atoi(argv[3]));
    return options;
}

static std::vector<Chunk> make_dataset(const Options& options)
{
    return terrain::make_dataset(options.grid_w, options.grid_d);
}

static ValidationResult validate_dataset(const std::vector<Chunk>& chunks,
                                         ReferenceScratch& reference,
                                         sbgm::MeshData& optimized)
{
    ValidationResult result;

    for (size_t i = 0; i < chunks.size(); ++i) {
        result.reference_quads += reference.run(chunks[i]);
        result.sbgm_quads += sbgm::mesh(chunks[i].voxels.data(),
                                        chunks[i].opaque_mask.data(), optimized);
        validator::validate(chunks[i].voxels.data(), reference.mesh_data,
                            reference.vertices, optimized, i);
    }
    std::printf("correctness: PASS (visible faces and materials match)\n");
    return result;
}

static void warm_up(const std::vector<Chunk>& chunks,
                    ReferenceScratch& reference,
                    sbgm::MeshData& optimized)
{
    for (const Chunk& chunk : chunks) {
        reference.run(chunk);
        sbgm::mesh(chunk.voxels.data(), chunk.opaque_mask.data(), optimized);
    }
}

static BenchmarkResult benchmark(const std::vector<Chunk>& chunks,
                                 int iterations,
                                 ReferenceScratch& reference,
                                 sbgm::MeshData& optimized)
{
    std::vector<double> reference_samples;
    std::vector<double> sbgm_samples;
    reference_samples.reserve((size_t)iterations);
    sbgm_samples.reserve((size_t)iterations);

    volatile uint64_t result_sink = 0;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        auto measure_reference = [&] {
            return measure_batch_us(chunks, [&](const Chunk& chunk) {
                return reference.run(chunk);
            }, result_sink);
        };
        auto measure_sbgm = [&] {
            return measure_batch_us(chunks, [&](const Chunk& chunk) {
                return sbgm::mesh(chunk.voxels.data(),
                                  chunk.opaque_mask.data(), optimized);
            }, result_sink);
        };

        if ((iteration & 1) != 0) {
            sbgm_samples.push_back(measure_sbgm());
            reference_samples.push_back(measure_reference());
        } else {
            reference_samples.push_back(measure_reference());
            sbgm_samples.push_back(measure_sbgm());
        }
    }

    return {summarize(reference_samples), summarize(sbgm_samples)};
}

static std::string format_integer(uint64_t value)
{
    std::string result = std::to_string(value);
    for (size_t position = result.size(); position > 3; position -= 3)
        result.insert(position - 3, 1, ',');
    return result;
}

static void print_report(const BenchmarkResult& benchmark_result,
                         const ValidationResult& validation,
                         size_t chunk_count)
{
    const Stats& bgm_stats = benchmark_result.reference;
    const Stats& sbgm_stats = benchmark_result.sbgm;
    const double speedup = bgm_stats.median_us / sbgm_stats.median_us;
    const std::string bgm_throughput =
        format_integer((uint64_t)std::llround(1'000'000.0 / bgm_stats.median_us));
    const std::string sbgm_throughput =
        format_integer((uint64_t)std::llround(1'000'000.0 / sbgm_stats.median_us));

    std::printf("\n%-12s %18s %12s %12s %14s %20s\n",
                "mesher", "median", "min", "max", "avg quads", "throughput");
    std::printf("%-12s %10.2f us/chunk %9.2f us %9.2f us %14.1f %12s chunks/s\n",
                "BGM", bgm_stats.median_us, bgm_stats.min_us, bgm_stats.max_us,
                (double)validation.reference_quads / chunk_count, bgm_throughput.c_str());
    std::printf("%-12s %10.2f us/chunk %9.2f us %9.2f us %14.1f %12s chunks/s\n",
                "SBGM", sbgm_stats.median_us, sbgm_stats.min_us, sbgm_stats.max_us,
                (double)validation.sbgm_quads / chunk_count, sbgm_throughput.c_str());
    std::printf("\nspeedup: %.2fx\n", speedup);
}

static int run(int argc, char** argv)
{
    const Options options = parse_options(argc, argv);
    const size_t chunk_count = (size_t)options.grid_w * (size_t)options.grid_d;

    std::printf("dataset: %dx%d padded terrain chunks, %d iterations\n",
                options.grid_w, options.grid_d, options.iterations);
    std::printf("\n");

    std::vector<Chunk> chunks = make_dataset(options);
    ReferenceScratch reference;
    sbgm::MeshData optimized;

    const ValidationResult validation = validate_dataset(chunks, reference, optimized);
    warm_up(chunks, reference, optimized);
    const BenchmarkResult result =
        benchmark(chunks, options.iterations, reference, optimized);
    print_report(result, validation, chunk_count);
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "\nerror: %s\n", error.what());
        return 1;
    }
}
