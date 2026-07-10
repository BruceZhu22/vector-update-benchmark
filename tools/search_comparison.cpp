// ===================================================================
// search_comparison.cpp
// Head-to-head comparison: HNSW vs DiskANN (Vamana) search performance
// Measures QPS vs Recall curves at various search parameters
// ===================================================================
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <cassert>
#include <omp.h>
#include <unordered_set>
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
static std::vector<std::vector<size_t>> compute_gt(
    const std::vector<std::vector<float>>& data,
    const std::vector<std::vector<float>>& queries,
    size_t k) 
{
    std::cout << "  Computing ground truth (brute force, " << queries.size() << " queries)...\n";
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
    std::cout << "  Ground truth computed.\n";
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
        std::unordered_set<size_t> gt_set(gt[q].begin(), gt[q].begin() + std::min(k, gt[q].size()));
        for (size_t i = 0; i < std::min(k, results[q].size()); ++i) {
            if (gt_set.count(results[q][i])) total_correct++;
        }
    }
    return (double)total_correct / (nq * k);
}

// -------------------------------------------------------------------
// Measure search QPS at a given ef/search_L parameter
// -------------------------------------------------------------------
struct SearchMeasurement {
    double recall;
    double qps;
    size_t ef_param;
};

static SearchMeasurement measure_search(
    VectorIndexAdapter* adapter,
    const std::string& algo_name,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& gt,
    size_t k,
    size_t ef_param,
    size_t threads)
{
    // Set search parameter
    std::unordered_map<std::string, std::string> p;
    if (algo_name == "hnsw" || algo_name == "mnru" || algo_name == "wolverine") {
        p["ef_search"] = std::to_string(ef_param);
    } else {
        p["search_L"] = std::to_string(ef_param);
    }
    adapter->set_parameters(p);

    size_t nq = queries.size();
    std::vector<std::vector<size_t>> results(nq);

    // Warm up 
    for (size_t q = 0; q < std::min((size_t)100, nq); ++q) {
        auto r = adapter->search(Vector(queries[q]), k);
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

// -------------------------------------------------------------------
// Get peak RSS in MB
// -------------------------------------------------------------------
static double get_peak_rss_mb() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss / 1024.0;
}

// -------------------------------------------------------------------
// main
// -------------------------------------------------------------------
int main(int argc, char* argv[]) {
    // Defaults  
    std::string base_path  = "datasets/sift/sift_base.fvecs";
    std::string query_path = "datasets/sift/sift_query.fvecs";
    std::string gt_path    = "datasets/sift/sift_groundtruth.ivecs";
    size_t base_size  = 0;       // 0 = load all
    size_t query_size = 10000;
    size_t k = 10;
    size_t threads = 48;
    std::string output_file = "";

    // Parse args
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--base" && i+1 < argc) base_path = argv[++i];
        else if (arg == "--query" && i+1 < argc) query_path = argv[++i];
        else if (arg == "--gt" && i+1 < argc) gt_path = argv[++i];
        else if (arg == "--base-size" && i+1 < argc) base_size = std::stoul(argv[++i]);
        else if (arg == "--query-size" && i+1 < argc) query_size = std::stoul(argv[++i]);
        else if (arg == "--k" && i+1 < argc) k = std::stoul(argv[++i]);
        else if (arg == "--threads" && i+1 < argc) threads = std::stoul(argv[++i]);
        else if (arg == "--output" && i+1 < argc) output_file = argv[++i];
    }

    printf("====================================================================\n");
    printf("      HNSW vs DiskANN (Vamana) Search Performance Comparison\n");
    printf("====================================================================\n");
    printf("  Base:    %s\n", base_path.c_str());
    printf("  Query:   %s\n", query_path.c_str());
    printf("  K: %zu  Threads: %zu\n", k, threads);
    printf("====================================================================\n\n");

    // ---------------------------------------------------------------
    // 1. Load data
    // ---------------------------------------------------------------
    printf("[1/5] Loading dataset...\n");
    auto base_vecs = load_fvecs(base_path, base_size);
    auto query_vecs = load_fvecs(query_path, query_size);
    size_t n = base_vecs.size();
    size_t dim = base_vecs[0].size();
    size_t nq = query_vecs.size();
    printf("  Base: %zu vectors, dim=%zu\n", n, dim);
    printf("  Queries: %zu vectors\n", nq);

    // ---------------------------------------------------------------
    // 2. Compute or load ground truth
    // ---------------------------------------------------------------
    printf("\n[2/5] Preparing ground truth...\n");
    std::vector<std::vector<size_t>> gt;
    
    // Try loading ivecs ground truth
    std::ifstream gt_file(gt_path, std::ios::binary);
    if (gt_file.good() && base_size == 0) {
        printf("  Loading ground truth from %s\n", gt_path.c_str());
        auto gt_raw = load_ivecs(gt_path, query_size);
        gt.resize(gt_raw.size());
        for (size_t i = 0; i < gt_raw.size(); ++i) {
            gt[i].resize(std::min(k, (size_t)gt_raw[i].size()));
            for (size_t j = 0; j < gt[i].size(); ++j)
                gt[i][j] = (size_t)gt_raw[i][j];
        }
    } else {
        gt = compute_gt(base_vecs, query_vecs, k);
    }

    // ---------------------------------------------------------------
    // 3. Build datasets
    // ---------------------------------------------------------------
    Dataset ds;
    for (size_t i = 0; i < n; ++i)
        ds.add_vector(Vector(base_vecs[i]));

    // ---------------------------------------------------------------
    // 4. Define algorithms and parameters to test
    // ---------------------------------------------------------------
    struct AlgoConfig {
        std::string name;
        std::string display_name;
        std::unordered_map<std::string, std::string> build_params;
        std::vector<size_t> ef_values;  // search parameter sweep
    };

    std::vector<AlgoConfig> algos;

    // HNSW: M=16, ef_construction=200
    {
        AlgoConfig cfg;
        cfg.name = "hnsw";
        cfg.display_name = "HNSW (M=16)";
        cfg.build_params = {
            {"max_elements", std::to_string(n + 1000)},
            {"M", "16"}, {"ef_construction", "200"},
            {"num_threads", std::to_string(threads)}
        };
        // Sweep ef from 10 to 300
        for (size_t ef : {10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 150, 200, 300})
            cfg.ef_values.push_back(ef);
        algos.push_back(cfg);
    }

    // Check which DiskANN variants are available
    auto factory_list = AdapterFactory::instance().get_available_algorithms();
    bool has_greator = false, has_diskann = false, has_ipdiskann = false, has_lmdiskann = false;
    for (auto& name : factory_list) {
        if (name == "greator") has_greator = true;
        if (name == "diskann") has_diskann = true;
        if (name == "ipdiskann") has_ipdiskann = true;
        if (name == "lmdiskann") has_lmdiskann = true;
    }

    // DiskANN variant (whichever is available)
    auto add_diskann_algo = [&](const std::string& key, const std::string& display, 
                                size_t R, size_t build_L) {
        AlgoConfig cfg;
        cfg.name = key;
        cfg.display_name = display;
        cfg.build_params = {
            {"max_points", std::to_string(n + 10000)},
            {"R", std::to_string(R)},
            {"build_L", std::to_string(build_L)},
            {"search_L", "100"},
            {"alpha", "1.2"},
            {"num_threads", std::to_string(threads)},
            {"threads", std::to_string(threads)}
        };
        // Sweep search_L from 10 to 300
        for (size_t L : {10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 150, 200, 300})
            cfg.ef_values.push_back(L);
        algos.push_back(cfg);
    };

    if (has_greator) {
        add_diskann_algo("greator", "Greator-DiskANN (R=48)", 48, 200);
    }
    if (has_ipdiskann) {
        add_diskann_algo("ipdiskann", "IP-DiskANN (R=64)", 64, 200);
    }
    if (has_lmdiskann) {
        add_diskann_algo("lmdiskann", "LM-DiskANN (R=64)", 64, 200);
    }
    if (has_diskann) {
        // Original FreshDiskANN - uses search_with_tags (slower path)
        AlgoConfig cfg;
        cfg.name = "diskann";
        cfg.display_name = "FreshDiskANN-Original (R=64)";
        cfg.build_params = {
            {"max_points", std::to_string(n + 10000)},
            {"build_R", "64"},
            {"build_L", "200"},
            {"search_L", "100"},
            {"alpha", "1.2"},
            {"num_threads", std::to_string(threads)},
            {"threads", std::to_string(threads)}
        };
        for (size_t L : {10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 150, 200, 300})
            cfg.ef_values.push_back(L);
        algos.push_back(cfg);
    }

    printf("\n[3/5] Available algorithms: ");
    for (auto& a : algos) printf("%s ", a.display_name.c_str());
    printf("\n\n");

    // ---------------------------------------------------------------
    // 5. Build and benchmark each algorithm
    // ---------------------------------------------------------------
    FILE* out = nullptr;
    if (!output_file.empty()) {
        out = fopen(output_file.c_str(), "w");
        fprintf(out, "algorithm,ef_param,recall@%zu,qps\n", k);
    }

    for (auto& algo : algos) {
        printf("====================================================================\n");
        printf("  Algorithm: %s\n", algo.display_name.c_str());
        printf("====================================================================\n");

        // Create adapter
        auto adapter = AdapterFactory::instance().create_adapter(algo.name);
        if (!adapter) {
            printf("  ERROR: Cannot create adapter '%s'\n", algo.name.c_str());
            continue;
        }

        adapter->set_parameters(algo.build_params);

        // Build
        printf("  Building index (%zu vectors)...\n", n);
        auto t0 = std::chrono::high_resolution_clock::now();
        adapter->build_index(ds);
        auto t1 = std::chrono::high_resolution_clock::now();
        double build_sec = std::chrono::duration<double>(t1 - t0).count();
        printf("  Build time: %.1f seconds\n", build_sec);
        printf("  Memory: %.1f MB\n\n", get_peak_rss_mb());

        // Sweep search parameters
        printf("  %-10s  %10s  %12s\n", "ef/L", "Recall@10", "QPS");
        printf("  %-10s  %10s  %12s\n", "------", "--------", "--------");

        for (size_t ef : algo.ef_values) {
            auto res = measure_search(adapter.get(), algo.name, query_vecs, gt, k, ef, threads);
            printf("  %-10zu  %10.4f  %12.0f\n", ef, res.recall, res.qps);
            
            if (out) {
                fprintf(out, "%s,%zu,%.6f,%.0f\n", algo.display_name.c_str(), ef, res.recall, res.qps);
            }
        }
        printf("\n");
    }

    if (out) fclose(out);

    // ---------------------------------------------------------------
    // Summary: show QPS at ~0.95 recall for all algorithms
    // ---------------------------------------------------------------
    printf("====================================================================\n");
    printf("  SUMMARY: Approximate QPS at ~0.95 Recall@%zu\n", k);
    printf("====================================================================\n");
    printf("  Re-running measurement at ~0.95 recall for each algorithm...\n\n");

    for (auto& algo : algos) {
        auto adapter = AdapterFactory::instance().create_adapter(algo.name);
        if (!adapter) continue;
        adapter->set_parameters(algo.build_params);
        adapter->build_index(ds);

        // Binary search for ef that gives ~0.95 recall
        size_t lo = algo.ef_values.front(), hi = algo.ef_values.back();
        size_t best_ef = hi;
        double best_qps = 0;
        double best_recall = 0;

        for (size_t ef : algo.ef_values) {
            auto res = measure_search(adapter.get(), algo.name, query_vecs, gt, k, ef, threads);
            if (res.recall >= 0.949 && (best_recall < 0.949 || res.qps > best_qps)) {
                best_ef = ef;
                best_qps = res.qps;
                best_recall = res.recall;
            }
        }

        printf("  %-35s  ef/L=%-5zu  Recall=%.4f  QPS=%9.0f\n",
               algo.display_name.c_str(), best_ef, best_recall, best_qps);
    }
    printf("====================================================================\n");

    return 0;
}
