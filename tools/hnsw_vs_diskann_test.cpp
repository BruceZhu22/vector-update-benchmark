// ===================================================================
// hnsw_vs_diskann_test.cpp
// Test HNSW and DiskANN on SIFT1M:
//   1) Build with 1M vectors, measure recall@10 and QPS at various ef/L
//   2) Insert 20K new vectors, measure recall@10 and QPS again
// ===================================================================
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <unordered_set>
#include <random>
#include <omp.h>
#include <sys/resource.h>

#include "vector_index_adapter.hpp"

using namespace vub;

// -------------------------------------------------------------------
// fvecs / ivecs loaders
// -------------------------------------------------------------------
static std::vector<std::vector<float>> load_fvecs(const std::string& path, size_t max_n = 0) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    std::vector<std::vector<float>> data;
    while (in.peek() != EOF) {
        int dim;
        in.read(reinterpret_cast<char*>(&dim), 4);
        if (!in) break;
        std::vector<float> v(dim);
        in.read(reinterpret_cast<char*>(v.data()), dim * sizeof(float));
        data.push_back(std::move(v));
        if (max_n > 0 && data.size() >= max_n) break;
    }
    return data;
}

static std::vector<std::vector<int>> load_ivecs(const std::string& path, size_t max_n = 0) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    std::vector<std::vector<int>> data;
    while (in.peek() != EOF) {
        int dim;
        in.read(reinterpret_cast<char*>(&dim), 4);
        if (!in) break;
        std::vector<int> v(dim);
        in.read(reinterpret_cast<char*>(v.data()), dim * sizeof(int));
        data.push_back(std::move(v));
        if (max_n > 0 && data.size() >= max_n) break;
    }
    return data;
}

// -------------------------------------------------------------------
// Brute-force ground truth
// -------------------------------------------------------------------
static std::vector<std::vector<size_t>> compute_gt_bruteforce(
    const std::vector<std::vector<float>>& data,
    const std::vector<std::vector<float>>& queries,
    size_t k)
{
    size_t nq = queries.size();
    size_t dim = queries[0].size();
    std::vector<std::vector<size_t>> gt(nq);

    #pragma omp parallel for schedule(dynamic, 10)
    for (size_t q = 0; q < nq; ++q) {
        std::vector<std::pair<float, size_t>> dists(data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            float d = 0;
            for (size_t j = 0; j < dim; ++j) {
                float diff = queries[q][j] - data[i][j];
                d += diff * diff;
            }
            dists[i] = {d, i};
        }
        std::partial_sort(dists.begin(), dists.begin() + k, dists.end());
        gt[q].resize(k);
        for (size_t i = 0; i < k; ++i) gt[q][i] = dists[i].second;
    }
    return gt;
}

// -------------------------------------------------------------------
// Recall@k
// -------------------------------------------------------------------
static double compute_recall(
    const std::vector<std::vector<size_t>>& gt,
    const std::vector<std::vector<size_t>>& results,
    size_t k)
{
    size_t nq = gt.size();
    size_t total_correct = 0;
    for (size_t q = 0; q < nq; ++q) {
        std::unordered_set<size_t> gt_set(gt[q].begin(),
            gt[q].begin() + std::min(k, gt[q].size()));
        for (size_t i = 0; i < std::min(k, results[q].size()); ++i) {
            if (gt_set.count(results[q][i])) total_correct++;
        }
    }
    return (double)total_correct / (nq * k);
}

// -------------------------------------------------------------------
// Measure search QPS
// -------------------------------------------------------------------
struct SearchMeasurement {
    double recall;
    double qps;
    size_t ef_param;
};

static SearchMeasurement measure_search(
    VectorIndexAdapter* adapter,
    const std::string& algo_key,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& gt,
    size_t k, size_t ef_param, size_t threads)
{
    // Set search parameter
    std::unordered_map<std::string, std::string> p;
    if (algo_key == "hnsw") {
        p["ef_search"] = std::to_string(ef_param);
    } else {
        // DiskANN uses L parameter
        // The CleANN adapter uses "L" for search_list_size
        p["L"] = std::to_string(ef_param);
    }
    adapter->set_parameters(p);

    size_t nq = queries.size();
    std::vector<std::vector<size_t>> results(nq);

    // Warm up
    for (size_t q = 0; q < std::min((size_t)100, nq); ++q) {
        adapter->search(Vector(queries[q]), k);
    }

    // Timed search
    auto t0 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 10)
    for (size_t q = 0; q < nq; ++q) {
        auto r = adapter->search(Vector(queries[q]), k);
        results[q] = r.neighbors;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();

    double recall = compute_recall(gt, results, k);
    double qps = nq / sec;
    return {recall, qps, ef_param};
}

static double get_rss_mb() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss / 1024.0;
}

// -------------------------------------------------------------------
// main
// -------------------------------------------------------------------
int main(int argc, char* argv[]) {
    std::string base_path  = "datasets/sift/sift_base.fvecs";
    std::string query_path = "datasets/sift/sift_query.fvecs";
    std::string gt_path    = "datasets/sift/sift_groundtruth.ivecs";
    size_t k = 10;
    size_t threads = 48;
    size_t insert_count = 20000;

    // Parse args
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--threads" && i+1 < argc) threads = std::stoul(argv[++i]);
        else if (arg == "--insert-count" && i+1 < argc) insert_count = std::stoul(argv[++i]);
        else if (arg == "--k" && i+1 < argc) k = std::stoul(argv[++i]);
    }

    printf("====================================================================\n");
    printf("  HNSW vs DiskANN (Original) on SIFT1M\n");
    printf("  Build 1M -> Search -> Insert %zuK -> Search\n", insert_count/1000);
    printf("  Threads: %zu   K: %zu\n", threads, k);
    printf("====================================================================\n\n");

    // ---------------------------------------------------------------
    // 1. Load dataset
    // ---------------------------------------------------------------
    printf("[1/6] Loading dataset...\n");
    auto base_vecs = load_fvecs(base_path);
    auto query_vecs = load_fvecs(query_path);
    size_t n = base_vecs.size();
    size_t dim = base_vecs[0].size();
    size_t nq = query_vecs.size();
    printf("  Base: %zu vectors, dim=%zu\n", n, dim);
    printf("  Queries: %zu vectors\n\n", nq);

    // ---------------------------------------------------------------
    // 2. Split: first (n - insert_count) for build, last insert_count for insert
    // ---------------------------------------------------------------
    size_t build_n = n - insert_count;
    printf("[2/6] Splitting dataset: build=%zu, insert=%zu\n\n", build_n, insert_count);

    // ---------------------------------------------------------------
    // 3. Compute ground truth for initial (build_n) and after insert (n)
    // ---------------------------------------------------------------
    printf("[3/6] Computing ground truth...\n");
    
    // GT for initial index (build_n vectors)
    std::vector<std::vector<float>> build_vecs(base_vecs.begin(), base_vecs.begin() + build_n);
    auto gt_initial = compute_gt_bruteforce(build_vecs, query_vecs, k);
    printf("  GT for initial %zu vectors: done\n", build_n);

    // GT for full dataset (all n vectors)
    auto gt_full = compute_gt_bruteforce(base_vecs, query_vecs, k);
    printf("  GT for full %zu vectors: done\n\n", n);

    // ---------------------------------------------------------------
    // 4. Define algorithms to test
    // ---------------------------------------------------------------
    struct AlgoConfig {
        std::string key;
        std::string display;
        std::unordered_map<std::string, std::string> build_params;
        std::vector<size_t> ef_values;
    };

    std::vector<AlgoConfig> algos;

    // HNSW
    {
        AlgoConfig cfg;
        cfg.key = "hnsw";
        cfg.display = "HNSW (M=16, ef_c=200)";
        cfg.build_params = {
            {"max_elements", std::to_string(n + 10000)},
            {"M", "16"}, {"ef_construction", "200"},
            {"num_threads", std::to_string(threads)}
        };
        cfg.ef_values = {10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300};
        algos.push_back(cfg);
    }

    // DiskANN (original via CleANN adapter alias)
    // Check if "diskann" adapter exists
    auto available = AdapterFactory::instance().get_available_algorithms();
    bool has_diskann = false;
    for (auto& a : available) {
        if (a == "diskann") { has_diskann = true; break; }
    }
    if (has_diskann) {
        AlgoConfig cfg;
        cfg.key = "diskann";
        cfg.display = "FreshDiskANN (R=64, L=100)";
        cfg.build_params = {
            {"max_points", std::to_string(n + 10000)},
            {"max_degree", "64"},
            {"L", "100"},
            {"num_threads", std::to_string(threads)},
        };
        cfg.ef_values = {10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300};
        algos.push_back(cfg);
    } else {
        printf("WARNING: 'diskann' adapter not available. Only testing HNSW.\n");
        printf("  Available adapters: ");
        for (auto& a : available) printf("%s ", a.c_str());
        printf("\n");
    }

    // ---------------------------------------------------------------
    // 5. Test each algorithm
    // ---------------------------------------------------------------
    for (auto& algo : algos) {
        printf("====================================================================\n");
        printf("  Algorithm: %s\n", algo.display.c_str());
        printf("====================================================================\n");

        auto adapter = AdapterFactory::instance().create_adapter(algo.key);
        if (!adapter) {
            printf("  ERROR: Cannot create adapter '%s'\n", algo.key.c_str());
            continue;
        }

        adapter->set_parameters(algo.build_params);

        // --- Phase A: Build with build_n vectors ---
        printf("\n  [A] Building index with %zu vectors...\n", build_n);
        Dataset build_ds;
        for (size_t i = 0; i < build_n; ++i)
            build_ds.add_vector(Vector(build_vecs[i]));

        auto t0 = std::chrono::high_resolution_clock::now();
        adapter->build_index(build_ds);
        auto t1 = std::chrono::high_resolution_clock::now();
        double build_sec = std::chrono::duration<double>(t1 - t0).count();
        printf("  Build time: %.1f seconds\n", build_sec);
        printf("  Memory: %.1f MB\n\n", get_rss_mb());

        // --- Phase B: Search on initial index ---
        printf("  [B] Search performance (BEFORE insert, %zu vectors):\n", build_n);
        printf("  %-10s  %10s  %12s\n", "ef/L", "Recall@10", "QPS");
        printf("  %-10s  %10s  %12s\n", "------", "--------", "--------");
        for (size_t ef : algo.ef_values) {
            auto res = measure_search(adapter.get(), algo.key, query_vecs, gt_initial, k, ef, threads);
            printf("  %-10zu  %10.4f  %12.0f\n", ef, res.recall, res.qps);
        }

        // --- Phase C: Insert 20K vectors ---
        printf("\n  [C] Inserting %zu vectors (IDs %zu..%zu)...\n", insert_count, build_n, n-1);
        auto ins_t0 = std::chrono::high_resolution_clock::now();
        for (size_t i = build_n; i < n; ++i) {
            adapter->insert_vector(Vector(base_vecs[i]), i);
        }
        auto ins_t1 = std::chrono::high_resolution_clock::now();
        double ins_sec = std::chrono::duration<double>(ins_t1 - ins_t0).count();
        double ips = insert_count / ins_sec;
        printf("  Insert time: %.2f seconds (%.0f IPS)\n", ins_sec, ips);
        printf("  Memory after insert: %.1f MB\n\n", get_rss_mb());

        // --- Phase D: Search after insert ---
        printf("  [D] Search performance (AFTER insert, %zu vectors):\n", n);
        printf("  %-10s  %10s  %12s\n", "ef/L", "Recall@10", "QPS");
        printf("  %-10s  %10s  %12s\n", "------", "--------", "--------");
        for (size_t ef : algo.ef_values) {
            auto res = measure_search(adapter.get(), algo.key, query_vecs, gt_full, k, ef, threads);
            printf("  %-10zu  %10.4f  %12.0f\n", ef, res.recall, res.qps);
        }

        printf("\n");
    }

    printf("====================================================================\n");
    printf("  TEST COMPLETE\n");
    printf("====================================================================\n");
    return 0;
}
