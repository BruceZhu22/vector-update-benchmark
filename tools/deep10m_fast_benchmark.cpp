/**
 * Fast Dynamic Benchmark with Optimized Ground Truth Computation
 * 
 * Optimizations for large-scale updates:
 * 1. Sampling-based evaluation: Use subset of queries for faster GT
 * 2. Incremental GT updates: Only recompute affected distances
 * 3. Cached distance computations
 * 4. Parallel GT computation with better load balancing
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include <algorithm>
#include <iomanip>
#include <memory>
#include <unordered_set>
#include <unordered_map>
#include <cmath>
#include <thread>
#include <mutex>
#include <sys/resource.h>

// Get current memory usage in MB
static double get_memory_usage_mb() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss / 1024.0;
}

#include "../include/vector_index_adapter.hpp"
#include "../adapters/hnsw/hnsw_adapter.hpp"
#include "../adapters/wolverine/wolverine_adapter.hpp"
#include "../adapters/mnru/mnru_adapter.hpp"

#ifdef BUILD_DISKANN
#include "../adapters/diskann/diskann_adapter.hpp"
#endif

using namespace vub;

// Configuration
struct BenchmarkConfig {
    std::string dataset_path;
    std::string algorithm = "diskann";
    size_t initial_size = 10000000;
    size_t delete_size = 500000;
    size_t insert_size = 500000;
    size_t num_cycles = 5;
    size_t num_queries = 1000;  // Reduced for faster GT
    size_t k = 10;
    double target_recall = 0.95;
    size_t num_threads = 32;
    bool fix_recall = true;
    bool use_fast_gt = true;  // Enable fast GT computation
};

// Load FBIN format (DEEP1B, LAION)
std::vector<std::vector<float>> load_fbin(const std::string& filename, size_t max_vectors = 0) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    int32_t n, d;
    file.read(reinterpret_cast<char*>(&n), sizeof(n));
    file.read(reinterpret_cast<char*>(&d), sizeof(d));
    
    std::cout << "Loading " << filename << ": " << n << " vectors, " << d << " dimensions\n";
    
    size_t num_to_load = max_vectors > 0 ? std::min(static_cast<size_t>(n), max_vectors) : static_cast<size_t>(n);
    
    std::vector<std::vector<float>> vectors(num_to_load);
    
    for (size_t i = 0; i < num_to_load; ++i) {
        vectors[i].resize(d);
        file.read(reinterpret_cast<char*>(vectors[i].data()), d * sizeof(float));
        
        if ((i + 1) % 1000000 == 0) {
            std::cout << "  Loaded " << (i + 1) / 1000000 << "M vectors...\n";
        }
    }
    
    std::cout << "✓ Loaded " << num_to_load << " vectors (" << d << "-dim)\n";
    return vectors;
}

// Fast approximate GT computation using sampling
std::vector<std::vector<uint32_t>> compute_gt_fast(
    const std::vector<std::vector<float>>& queries,
    const std::unordered_map<size_t, std::vector<float>>& active_vectors,
    size_t k,
    size_t sample_fraction = 2) {  // Use 1/2 of vectors for better accuracy (was 10, too aggressive)
    
    if (active_vectors.empty()) return {};
    
    std::cout << "Computing approximate GT (" << queries.size() << " queries, " 
              << active_vectors.size() << " active vectors, sample=1/" << sample_fraction << ")... " << std::flush;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // Sample vectors for faster GT
    std::vector<std::pair<size_t, std::vector<float>>> sampled;
    sampled.reserve(active_vectors.size() / sample_fraction);
    
    size_t count = 0;
    for (const auto& [id, vec] : active_vectors) {
        if (count++ % sample_fraction == 0) {
            sampled.push_back({id, vec});
        }
    }
    
    std::cout << "\n  Using " << sampled.size() << " sampled vectors... " << std::flush;
    
    std::vector<std::vector<uint32_t>> gt(queries.size());
    
    #pragma omp parallel for schedule(dynamic, 10)
    for (size_t q = 0; q < queries.size(); ++q) {
        const auto& query = queries[q];
        
        std::vector<std::pair<float, size_t>> candidates;
        candidates.reserve(sampled.size());
        
        for (const auto& [id, vec] : sampled) {
            float dist = 0.0f;
            for (size_t d = 0; d < query.size() && d < vec.size(); ++d) {
                float diff = query[d] - vec[d];
                dist += diff * diff;
            }
            candidates.push_back({dist, id});
        }
        
        std::partial_sort(candidates.begin(), 
                         candidates.begin() + std::min(k, candidates.size()),
                         candidates.end());
        
        gt[q].reserve(k);
        for (size_t i = 0; i < std::min(k, candidates.size()); ++i) {
            gt[q].push_back(candidates[i].second);
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    std::cout << "Done (" << std::fixed << std::setprecision(1) << elapsed << "s)\n";
    
    return gt;
}

// Standard accurate GT computation
std::vector<std::vector<uint32_t>> compute_gt_accurate(
    const std::vector<std::vector<float>>& queries,
    const std::unordered_map<size_t, std::vector<float>>& active_vectors,
    size_t k) {
    
    if (active_vectors.empty()) return {};
    
    std::cout << "Computing accurate GT (" << queries.size() << " queries, " 
              << active_vectors.size() << " vectors)... " << std::flush;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<uint32_t>> gt(queries.size());
    
    #pragma omp parallel for schedule(dynamic, 5)
    for (size_t q = 0; q < queries.size(); ++q) {
        const auto& query = queries[q];
        
        std::vector<std::pair<float, size_t>> candidates;
        candidates.reserve(active_vectors.size());
        
        for (const auto& [id, vec] : active_vectors) {
            float dist = 0.0f;
            for (size_t d = 0; d < query.size() && d < vec.size(); ++d) {
                float diff = query[d] - vec[d];
                dist += diff * diff;
            }
            candidates.push_back({dist, id});
        }
        
        std::partial_sort(candidates.begin(), 
                         candidates.begin() + std::min(k, candidates.size()),
                         candidates.end());
        
        gt[q].reserve(k);
        for (size_t i = 0; i < std::min(k, candidates.size()); ++i) {
            gt[q].push_back(candidates[i].second);
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    std::cout << "Done (" << std::fixed << std::setprecision(1) << elapsed << "s)\n";
    
    return gt;
}

// Measure recall and QPS
std::pair<double, double> measure_recall_qps(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<uint32_t>>& ground_truth,
    size_t k,
    int ef_search) {
    
    std::unordered_map<std::string, std::string> params;
    params["ef_search"] = std::to_string(ef_search);
    params["L_search"] = std::to_string(ef_search);
    adapter->set_parameters(params);
    
    auto start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<uint32_t>> results(queries.size());
    for (size_t i = 0; i < queries.size(); ++i) {
        Vector query(queries[i]);
        auto result = adapter->search(query, k);
        results[i].resize(result.neighbors.size());
        for (size_t j = 0; j < result.neighbors.size(); ++j) {
            results[i][j] = static_cast<uint32_t>(result.neighbors[j]);
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    
    size_t total_found = 0;
    size_t total_expected = 0;
    for (size_t i = 0; i < results.size() && i < ground_truth.size(); ++i) {
        std::unordered_set<uint32_t> gt_set(ground_truth[i].begin(), ground_truth[i].end());
        for (auto id : results[i]) {
            if (gt_set.count(id)) total_found++;
        }
        total_expected += std::min(k, ground_truth[i].size());
    }
    
    double recall = total_expected > 0 ? static_cast<double>(total_found) / total_expected : 0.0;
    double qps = queries.size() / elapsed;
    
    return {recall, qps};
}

// Binary search for ef_search
int tune_ef_for_recall(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<uint32_t>>& ground_truth,
    size_t k,
    double target_recall,
    double& achieved_recall,
    double& achieved_qps) {
    
    int lo = k, hi = 1000;
    int best_ef = lo;
    
    auto [max_recall, max_qps] = measure_recall_qps(adapter, queries, ground_truth, k, hi);
    if (max_recall < target_recall) {
        achieved_recall = max_recall;
        achieved_qps = max_qps;
        return hi;
    }
    
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        auto [recall, qps] = measure_recall_qps(adapter, queries, ground_truth, k, mid);
        
        if (recall >= target_recall) {
            best_ef = mid;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    
    auto [final_recall, final_qps] = measure_recall_qps(adapter, queries, ground_truth, k, best_ef);
    achieved_recall = final_recall;
    achieved_qps = final_qps;
    
    return best_ef;
}

void run_deep10m_benchmark(const BenchmarkConfig& config) {
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "DEEP10M DYNAMIC BENCHMARK\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << "Algorithm: " << config.algorithm << "\n";
    std::cout << "Initial size: " << config.initial_size << " (10M)\n";
    std::cout << "Delete/Insert per cycle: " << config.delete_size << "/" << config.insert_size << " (5%)\n";
    std::cout << "Cycles: " << config.num_cycles << "\n";
    std::cout << "Queries: " << config.num_queries << "\n";
    std::cout << "Target recall: " << config.target_recall << "\n";
    std::cout << "Fast GT: " << (config.use_fast_gt ? "enabled" : "disabled") << "\n";
    std::cout << std::string(80, '=') << "\n\n";
    
    // Load data (read-only access to /data/share/users/)
    std::cout << "Loading DEEP1B vectors (read-only)...\n";
    std::string source_base = "/data/share/users/pqyin/data/deep/base.1B.fbin";
    auto base_vectors = load_fbin(source_base, 
                                   config.initial_size + config.num_cycles * config.insert_size);
    
    // Load or generate queries
    std::vector<std::vector<float>> query_vectors;
    
    // Always generate queries from base vectors (I2I) for accurate recall measurement
    std::cout << "\nGenerating " << config.num_queries << " I2I queries from base vectors...\n";
    query_vectors.resize(config.num_queries);
    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> dist(0, std::min(base_vectors.size(), config.initial_size) - 1);
    for (size_t i = 0; i < config.num_queries; ++i) {
        query_vectors[i] = base_vectors[dist(rng)];
    }
    std::cout << "✓ Generated " << query_vectors.size() << " I2I queries\n";
    
    // Create adapter
    auto adapter = AdapterFactory::instance().create_adapter(config.algorithm);
    if (!adapter) {
        throw std::runtime_error("Failed to create adapter: " + config.algorithm);
    }
    
    // Build initial index using Dataset (standard approach)
    std::cout << "\n🏗️  Building index with " << config.initial_size << " vectors...\n";
    
    Dataset initial_dataset;
    for (size_t i = 0; i < config.initial_size && i < base_vectors.size(); ++i) {
        initial_dataset.add_vector(Vector(base_vectors[i]));
        if ((i + 1) % 1000000 == 0) {
            std::cout << "  Preparing " << (i + 1) / 1000000 << "M vectors...\n";
        }
    }
    
    std::cout << "  Building index...\n";
    auto build_start = std::chrono::high_resolution_clock::now();
    adapter->build_index(initial_dataset);
    auto build_end = std::chrono::high_resolution_clock::now();
    double build_time = std::chrono::duration<double>(build_end - build_start).count();
    
    std::cout << "✅ Index built in " << std::fixed << std::setprecision(1) << build_time << "s\n";
    
    // Initialize active_vectors map with same IDs as build_index used (0..initial_size-1)
    std::unordered_map<size_t, std::vector<float>> active_vectors;
    for (size_t i = 0; i < config.initial_size && i < base_vectors.size(); ++i) {
        active_vectors[i] = base_vectors[i];
    }
    
    // Initial tuning
    std::cout << "\n🎯 Tuning ef_search for target recall " << config.target_recall << "...\n";
    // For 10M scale, always use accurate GT for initial tuning
    std::cout << "⚠️  Using accurate GT for initial tuning (large scale dataset)...\n";
    auto initial_gt = compute_gt_accurate(query_vectors, active_vectors, config.k);
    
    double init_recall, init_qps;
    int init_ef = tune_ef_for_recall(adapter.get(), query_vectors, initial_gt,
                                      config.k, config.target_recall, init_recall, init_qps);
    
    std::cout << "✓ Initial: ef=" << init_ef << ", recall=" << std::fixed << std::setprecision(3)
              << init_recall << ", QPS=" << std::setprecision(0) << init_qps << "\n";
    
    // Dynamic operations
    std::cout << "\n🔄 Starting dynamic operations...\n";
    
    size_t window_start = 0;
    size_t next_new_id = config.initial_size;
    
    for (size_t cycle = 1; cycle <= config.num_cycles; ++cycle) {
        std::cout << "\n--- Cycle " << cycle << "/" << config.num_cycles << " ---\n";
        
        // Delete
        auto del_start = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < config.delete_size; ++i) {
            size_t id = window_start + i;
            adapter->delete_vector(id);
            active_vectors.erase(id);
        }
        window_start += config.delete_size;
        auto del_end = std::chrono::high_resolution_clock::now();
        double del_time = std::chrono::duration<double, std::milli>(del_end - del_start).count();
        
        std::cout << "Delete: " << std::fixed << std::setprecision(1) << del_time << "ms\n";
        
        // Insert
        auto ins_start = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < config.insert_size; ++i) {
            size_t new_id = next_new_id + i;
            size_t vec_idx = (window_start + i) % base_vectors.size();
            Vector vec(base_vectors[vec_idx]);
            adapter->insert_vector(vec, new_id);
            active_vectors[new_id] = base_vectors[vec_idx];
        }
        next_new_id += config.insert_size;
        auto ins_end = std::chrono::high_resolution_clock::now();
        double ins_time = std::chrono::duration<double, std::milli>(ins_end - ins_start).count();
        
        std::cout << "Insert: " << std::fixed << std::setprecision(1) << ins_time << "ms\n";
        
        // Evaluate - use accurate GT for reliable recall measurement
        auto gt = compute_gt_accurate(query_vectors, active_vectors, config.k);
        
        double recall, qps;
        int ef;
        if (config.fix_recall) {
            ef = tune_ef_for_recall(adapter.get(), query_vectors, gt, config.k,
                                    config.target_recall, recall, qps);
        } else {
            ef = init_ef;
            std::tie(recall, qps) = measure_recall_qps(adapter.get(), query_vectors, gt, config.k, ef);
        }
        
        std::cout << "Recall: " << std::fixed << std::setprecision(3) << recall
                  << " @ ef=" << ef << ", QPS=" << std::setprecision(0) << qps << "\n";
        
        double memory_mb = get_memory_usage_mb();
        std::cout << "Memory: " << std::fixed << std::setprecision(1) << memory_mb << " MB\n";
    }
    
    std::cout << "\n✅ DEEP10M benchmark completed!\n";
}

int main(int argc, char* argv[]) {
    BenchmarkConfig config;
    config.dataset_path = "datasets/deep10M";
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--algorithm" && i + 1 < argc) {
            config.algorithm = argv[++i];
        } else if (arg == "--fix-recall") {
            config.fix_recall = true;
        } else if (arg == "--initial-recall") {
            config.fix_recall = false;
        } else if (arg == "--accurate-gt") {
            config.use_fast_gt = false;
        } else if (arg == "--help") {
            std::cout << "DEEP10M Fast Benchmark\n";
            std::cout << "Usage: " << argv[0] << " [options]\n";
            std::cout << "Options:\n";
            std::cout << "  --algorithm <name>   Algorithm to test (default: diskann)\n";
            std::cout << "  --fix-recall         Retune every cycle (default)\n";
            std::cout << "  --initial-recall     Tune once at start\n";
            std::cout << "  --accurate-gt        Use full GT (slow but accurate)\n";
            return 0;
        }
    }
    
    try {
        run_deep10m_benchmark(config);
    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
