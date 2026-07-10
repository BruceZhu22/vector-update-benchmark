/**
 * LAION-400M Benchmark Tool
 * 
 * Tests dynamic update performance on LAION CLIP embeddings (512-dim)
 * 
 * Two scenarios:
 * 1. T2I (Text-to-Image): OOD scenario - text queries on image index
 * 2. I2I (Image-to-Image): In-distribution scenario - image queries on image index
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include <algorithm>
#include <iomanip>
#include <set>
#include <memory>
#include <unordered_set>
#include <unordered_map>
#include <cmath>
#include <cstring>
#include <thread>
#include <mutex>
#include <atomic>

#include "../include/vector_index_adapter.hpp"
#include "../adapters/hnsw/hnsw_adapter.hpp"
#include "../adapters/wolverine/wolverine_adapter.hpp"
#include "../adapters/mnru/mnru_adapter.hpp"

// DiskANN-based adapters are mutually exclusive - include based on build configuration
// These BUILD_* macros are defined in CMakeLists.txt based on DISKANN_VARIANT selection
#ifdef BUILD_GREATOR
#include "../adapters/greator/greator_adapter.hpp"
#endif
#ifdef BUILD_IPDISKANN
#include "../adapters/ipdiskann/ipdiskann_adapter.hpp"
#endif
#ifdef BUILD_LMDISKANN
#include "../adapters/lmdiskann/lmdiskann_adapter.hpp"
#endif
#ifdef BUILD_CLEANN
#include "../adapters/cleann/cleann_adapter.hpp"
#endif

using namespace vub;

// ============================================================================
// Data Loading Utilities
// ============================================================================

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
        
        if ((i + 1) % 100000 == 0) {
            std::cout << "  Loaded " << (i + 1) << " vectors...\n";
        }
    }
    
    return vectors;
}

// Load ground truth in DiskANN format: [nq, k, then nq*k indices, then nq*k distances]
std::vector<std::vector<uint32_t>> load_gt_diskann(const std::string& filename, size_t num_queries, size_t k) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open GT file: " + filename);
    }
    
    int32_t nq, gt_k;
    file.read(reinterpret_cast<char*>(&nq), sizeof(nq));
    file.read(reinterpret_cast<char*>(&gt_k), sizeof(gt_k));
    
    std::cout << "GT file: " << nq << " queries, k=" << gt_k << "\n";
    
    size_t queries_to_load = std::min(static_cast<size_t>(nq), num_queries);
    size_t k_to_use = std::min(static_cast<size_t>(gt_k), k);
    
    std::vector<std::vector<uint32_t>> gt(queries_to_load);
    
    // Read indices (all queries, all k)
    std::vector<uint32_t> all_indices(static_cast<size_t>(nq) * gt_k);
    file.read(reinterpret_cast<char*>(all_indices.data()), all_indices.size() * sizeof(uint32_t));
    
    for (size_t i = 0; i < queries_to_load; ++i) {
        gt[i].resize(k_to_use);
        for (size_t j = 0; j < k_to_use; ++j) {
            gt[i][j] = all_indices[i * gt_k + j];
        }
    }
    
    return gt;
}

// ============================================================================
// Benchmark Results
// ============================================================================

struct BenchmarkResults {
    std::string algorithm_name;
    std::string scenario;  // "T2I" or "I2I"
    size_t dimension;
    size_t initial_size;
    size_t num_queries;
    size_t k;
    
    // Per-cycle metrics
    std::vector<double> cycle_recalls;
    std::vector<double> cycle_qps;
    std::vector<double> cycle_delete_times_ms;
    std::vector<double> cycle_insert_times_ms;
    std::vector<int> cycle_ef_search;
    std::vector<double> cycle_memory_mb;  // Memory usage per cycle
    
    // Distance computation metrics per cycle
    std::vector<double> cycle_insert_dist_comps;   // Avg distance computations per insert
    std::vector<double> cycle_delete_dist_comps;   // Avg distance computations per delete
    
    // Degree stats per cycle
    std::vector<double> avg_degrees;
    std::vector<int> max_degrees;
    std::vector<int> min_degrees;
    
    double build_time_sec;
    double initial_recall;
    double initial_qps;
    int initial_ef_search;
    double initial_memory_mb;  // Initial memory usage after build
};

// ============================================================================
// Recall Calculation
// ============================================================================

double calculate_recall(const std::vector<std::vector<uint32_t>>& results,
                        const std::vector<std::vector<uint32_t>>& ground_truth,
                        size_t k,
                        const std::unordered_set<size_t>& deleted_ids = {}) {
    if (results.empty() || ground_truth.empty()) return 0.0;
    
    size_t total_found = 0;
    size_t total_expected = 0;
    
    for (size_t i = 0; i < results.size() && i < ground_truth.size(); ++i) {
        std::unordered_set<uint32_t> result_set(results[i].begin(), 
                                                 results[i].begin() + std::min(k, results[i].size()));
        
        size_t found = 0;
        size_t expected = 0;
        for (size_t j = 0; j < ground_truth[i].size() && expected < k; ++j) {
            uint32_t gt_id = ground_truth[i][j];
            if (deleted_ids.find(gt_id) != deleted_ids.end()) continue;
            
            expected++;
            if (result_set.count(gt_id)) {
                found++;
            }
        }
        
        total_found += found;
        total_expected += expected;
    }
    
    return total_expected > 0 ? static_cast<double>(total_found) / total_expected : 0.0;
}

// ============================================================================
// Measure recall and QPS at fixed ef_search
// ============================================================================

void measure_at_ef(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<uint32_t>>& ground_truth,
    size_t k,
    int ef_search,
    const std::unordered_set<size_t>& deleted_ids,
    double& recall,
    double& qps) {
    
    std::unordered_map<std::string, std::string> params;
    params["ef_search"] = std::to_string(ef_search);
    adapter->set_parameters(params);
    
    auto start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<uint32_t>> results;
    for (const auto& q : queries) {
        Vector query(q);
        auto result = adapter->search(query, k);
        std::vector<uint32_t> ids;
        for (size_t id : result.neighbors) {
            ids.push_back(static_cast<uint32_t>(id));
        }
        results.push_back(ids);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    
    recall = calculate_recall(results, ground_truth, k, deleted_ids);
    qps = queries.size() / elapsed;
}

// ============================================================================
// Auto-tune ef_search for target recall using binary search
// ============================================================================

// Helper function to measure recall at a given ef_search
std::pair<double, double> measure_recall_at_ef(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<uint32_t>>& ground_truth,
    size_t k,
    int ef_search,
    const std::unordered_set<size_t>& deleted_ids) {
    
    std::unordered_map<std::string, std::string> params;
    params["ef_search"] = std::to_string(ef_search);
    adapter->set_parameters(params);
    
    auto start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<uint32_t>> results;
    for (const auto& q : queries) {
        Vector query(q);
        auto result = adapter->search(query, k);
        std::vector<uint32_t> ids;
        for (size_t id : result.neighbors) {
            ids.push_back(static_cast<uint32_t>(id));
        }
        results.push_back(ids);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    
    double recall = calculate_recall(results, ground_truth, k, deleted_ids);
    double qps = queries.size() / elapsed;
    
    return {recall, qps};
}

int auto_tune_ef_search(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<uint32_t>>& ground_truth,
    size_t k,
    double target_recall,
    const std::unordered_set<size_t>& deleted_ids,
    double& achieved_recall,
    double& achieved_qps,
    bool match_exact = false) {  // If true, find ef closest to target (not >= target)
    
    // Binary search for ef_search that achieves target recall
    int lo = std::max(static_cast<int>(k), 1);  // Start from at least k (DiskANN requires L >= k)
    int hi = 1000;
    int best_ef = lo;
    achieved_recall = 0.0;
    achieved_qps = 0.0;
    
    // First check recall at minimum ef
    auto [min_recall, min_qps] = measure_recall_at_ef(adapter, queries, ground_truth, k, lo, deleted_ids);
    
    // If match_exact mode and min recall already exceeds target significantly, use min ef
    if (match_exact && min_recall > target_recall + 0.05) {
        // Even minimum ef gives much higher recall than target
        // Just return minimum ef
        achieved_recall = min_recall;
        achieved_qps = min_qps;
        return lo;
    }
    
    // First check if target is achievable at max ef
    auto [max_recall, max_qps] = measure_recall_at_ef(adapter, queries, ground_truth, k, hi, deleted_ids);
    if (max_recall < target_recall) {
        // Target not achievable, return max ef with best recall
        achieved_recall = max_recall;
        achieved_qps = max_qps;
        return hi;
    }
    
    // Binary search to find smallest ef that achieves target recall
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        auto [recall, qps] = measure_recall_at_ef(adapter, queries, ground_truth, k, mid, deleted_ids);
        
        if (recall >= target_recall) {
            hi = mid;
            best_ef = mid;
            achieved_recall = recall;
            achieved_qps = qps;
        } else {
            lo = mid + 1;
        }
    }
    
    // Final measurement at best_ef
    auto [final_recall, final_qps] = measure_recall_at_ef(adapter, queries, ground_truth, k, best_ef, deleted_ids);
    achieved_recall = final_recall;
    achieved_qps = final_qps;
    
    return best_ef;
}

// ============================================================================
// Get Index Degree Statistics
// ============================================================================

void get_degree_stats(VectorIndexAdapter* adapter, double& avg, int& max_deg, int& min_deg) {
    avg = 0.0;
    max_deg = 0;
    min_deg = 0;
    
    // Try different adapter types
    if (auto* hnsw = dynamic_cast<HNSWAdapter*>(adapter)) {
        auto stats = hnsw->get_degree_stats();
        avg = stats.avg_degree;
        max_deg = static_cast<int>(stats.max_degree);
        min_deg = static_cast<int>(stats.min_degree);
    } else if (auto* wolverine = dynamic_cast<WolverineAdapter*>(adapter)) {
        auto stats = wolverine->get_degree_stats();
        avg = stats.avg_degree;
        max_deg = static_cast<int>(stats.max_degree);
        min_deg = static_cast<int>(stats.min_degree);
    } else if (auto* mnru = dynamic_cast<MNRUAdapter*>(adapter)) {
        auto stats = mnru->get_degree_stats();
        avg = stats.avg_degree;
        max_deg = static_cast<int>(stats.max_degree);
        min_deg = static_cast<int>(stats.min_degree);
    }
}

// ============================================================================
// Distance Computation Tracking (All algorithms)
// ============================================================================

long get_distance_computations(VectorIndexAdapter* adapter) {
    if (auto* hnsw = dynamic_cast<HNSWAdapter*>(adapter)) {
        return hnsw->get_distance_computations();
    }
    if (auto* mnru = dynamic_cast<MNRUAdapter*>(adapter)) {
        return mnru->get_distance_computations();
    }
    if (auto* wolverine = dynamic_cast<WolverineAdapter*>(adapter)) {
        return wolverine->get_distance_computations();
    }
#ifdef BUILD_GREATOR
    if (auto* greator = dynamic_cast<GreatorAdapter*>(adapter)) {
        return greator->get_distance_computations();
    }
#endif
#ifdef BUILD_IPDISKANN
    if (auto* ipdiskann = dynamic_cast<IPDiskANNAdapter*>(adapter)) {
        return ipdiskann->get_distance_computations();
    }
#endif
#ifdef BUILD_LMDISKANN
    if (auto* lmdiskann = dynamic_cast<LMDiskANNAdapter*>(adapter)) {
        return lmdiskann->get_distance_computations();
    }
#endif
#ifdef BUILD_CLEANN
    if (auto* cleann = dynamic_cast<CleANNAdapter*>(adapter)) {
        return cleann->get_distance_computations();
    }
#endif
    return -1;  // Not supported
}

void reset_distance_computations(VectorIndexAdapter* adapter) {
    if (auto* hnsw = dynamic_cast<HNSWAdapter*>(adapter)) {
        hnsw->reset_distance_computations();
    }
    if (auto* mnru = dynamic_cast<MNRUAdapter*>(adapter)) {
        mnru->reset_distance_computations();
    }
    if (auto* wolverine = dynamic_cast<WolverineAdapter*>(adapter)) {
        wolverine->reset_distance_computations();
    }
#ifdef BUILD_GREATOR
    if (auto* greator = dynamic_cast<GreatorAdapter*>(adapter)) {
        greator->reset_distance_computations();
    }
#endif
#ifdef BUILD_IPDISKANN
    if (auto* ipdiskann = dynamic_cast<IPDiskANNAdapter*>(adapter)) {
        ipdiskann->reset_distance_computations();
    }
#endif
#ifdef BUILD_LMDISKANN
    if (auto* lmdiskann = dynamic_cast<LMDiskANNAdapter*>(adapter)) {
        lmdiskann->reset_distance_computations();
    }
#endif
#ifdef BUILD_CLEANN
    if (auto* cleann = dynamic_cast<CleANNAdapter*>(adapter)) {
        cleann->reset_distance_computations();
    }
#endif
}

// ============================================================================
// Multi-threaded Insert/Delete Operations
// ============================================================================

// Global configuration for number of threads
// Use 96 threads for high-core server
static size_t g_num_threads = 96;

void set_benchmark_threads(size_t num_threads) {
    g_num_threads = num_threads > 0 ? num_threads : std::min(96ul, (unsigned long)std::thread::hardware_concurrency());
}

// Check if algorithm supports multi-threaded insertion
bool supports_parallel_insert(const std::string& algo_name) {
    // HNSW-based algorithms support parallel insertion
    // DiskANN-based algorithms also support multi-threaded insertion
    // Note: Algorithm names are case-sensitive - check both forms
    return (algo_name == "HNSW" || algo_name == "Wolverine" || algo_name == "MN-RU" ||
            algo_name == "greator" || algo_name == "Greator" ||
            algo_name == "ipdiskann" || algo_name == "IPDiskANN" ||
            algo_name == "lmdiskann" || algo_name == "LMDiskANN" ||
            algo_name == "cleann" || algo_name == "CleANN" ||
            algo_name == "diskann" || algo_name == "DiskANN" ||
            algo_name.find("CleANN") != std::string::npos ||
            algo_name.find("DiskANN") != std::string::npos);
}

// Multi-threaded insert for HNSW-based indexes
void parallel_insert(VectorIndexAdapter* adapter, 
                     const std::vector<std::vector<float>>& base_vectors,
                     size_t start_id, size_t count, size_t num_threads = 0) {
    std::string algo_name = adapter->get_algorithm_name();
    
    // DiskANN-based algorithms should use single-threaded insertion
    if (!supports_parallel_insert(algo_name)) {
        for (size_t i = 0; i < count; ++i) {
            size_t vector_idx = start_id + i;
            if (vector_idx < base_vectors.size()) {
                Vector new_vector(base_vectors[vector_idx]);
                adapter->insert_vector(new_vector, vector_idx);
            }
        }
        return;
    }
    
    if (num_threads == 0) num_threads = g_num_threads;
    if (num_threads > count) num_threads = count;
    // Cap at 96 threads for high-core server
    num_threads = std::min(num_threads, (size_t)96);
    
    std::vector<std::thread> threads;
    size_t chunk_size = count / num_threads;
    
    for (size_t t = 0; t < num_threads; ++t) {
        size_t t_start = t * chunk_size;
        size_t t_end = (t == num_threads - 1) ? count : (t + 1) * chunk_size;
        
        threads.emplace_back([adapter, &base_vectors, start_id, t_start, t_end]() {
            for (size_t i = t_start; i < t_end; ++i) {
                size_t vector_idx = start_id + i;
                if (vector_idx < base_vectors.size()) {
                    Vector new_vector(base_vectors[vector_idx]);
                    adapter->insert_vector(new_vector, vector_idx);
                }
            }
        });
    }
    
    for (auto& t : threads) {
        t.join();
    }
}

// Multi-threaded delete for HNSW-based indexes (mark delete is thread-safe)
void parallel_delete(VectorIndexAdapter* adapter,
                     const std::vector<size_t>& ids_to_delete, size_t num_threads = 0) {
    if (num_threads == 0) num_threads = g_num_threads;
    if (num_threads > ids_to_delete.size()) num_threads = ids_to_delete.size();
    
    std::vector<std::thread> threads;
    size_t chunk_size = ids_to_delete.size() / num_threads;
    
    for (size_t t = 0; t < num_threads; ++t) {
        size_t t_start = t * chunk_size;
        size_t t_end = (t == num_threads - 1) ? ids_to_delete.size() : (t + 1) * chunk_size;
        
        threads.emplace_back([adapter, &ids_to_delete, t_start, t_end]() {
            for (size_t i = t_start; i < t_end; ++i) {
                adapter->delete_vector(ids_to_delete[i]);
            }
        });
    }
    
    for (auto& t : threads) {
        t.join();
    }
}

// ============================================================================
// Compute Ground Truth by Brute Force
// ============================================================================

std::vector<std::vector<uint32_t>> compute_gt_bruteforce(
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<float>>& base,
    const std::unordered_set<size_t>& active_ids,
    size_t k) {
    
    std::vector<std::vector<uint32_t>> gt(queries.size());
    
    #pragma omp parallel for num_threads(96)
    for (size_t q = 0; q < queries.size(); ++q) {
        // Compute distances to all active vectors
        std::vector<std::pair<float, uint32_t>> distances;
        distances.reserve(active_ids.size());
        
        for (size_t id : active_ids) {
            if (id >= base.size()) continue;
            
            float dist = 0.0f;
            for (size_t d = 0; d < queries[q].size(); ++d) {
                float diff = queries[q][d] - base[id][d];
                dist += diff * diff;
            }
            distances.emplace_back(dist, static_cast<uint32_t>(id));
        }
        
        // Partial sort to get top-k
        size_t top_k = std::min(k, distances.size());
        std::partial_sort(distances.begin(), distances.begin() + top_k, distances.end());
        
        gt[q].resize(top_k);
        for (size_t i = 0; i < top_k; ++i) {
            gt[q][i] = distances[i].second;
        }
    }
    
    return gt;
}

// ============================================================================
// I2I Benchmark (In-distribution) - samples queries from base
// ============================================================================

BenchmarkResults run_laion_i2i_benchmark(
    const std::string& algorithm_name,
    const std::string& base_path,
    size_t initial_size,
    size_t delete_size,
    size_t insert_size,
    size_t num_cycles,
    size_t num_queries,
    size_t k,
    double target_recall) {
    
    BenchmarkResults results;
    results.algorithm_name = algorithm_name;
    results.scenario = "I2I";
    results.initial_size = initial_size;
    results.num_queries = num_queries;
    results.k = k;
    
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "LAION I2I BENCHMARK: " << algorithm_name << " @ " 
              << (target_recall * 100) << "% target recall\n";
    std::cout << std::string(80, '=') << "\n";
    
    // Create adapter
    auto adapter = AdapterFactory::instance().create_adapter(algorithm_name);
    if (!adapter) {
        throw std::runtime_error("Failed to create adapter for " + algorithm_name);
    }
    
    // Set build parameters for CleANN/DiskANN
    // For I2I (in-distribution), use R=16, L=60 for ~95% recall
    bool is_cleann_diskann = (algorithm_name == "cleann" || algorithm_name == "diskann" || 
        algorithm_name == "CleANN" || algorithm_name == "DiskANN" ||
        algorithm_name == "ipdiskann" || algorithm_name == "IPDiskANN" || algorithm_name == "ip-diskann" ||
        algorithm_name == "lmdiskann" || algorithm_name == "LMDiskANN" || algorithm_name == "lm-diskann" ||
        algorithm_name.find("CleANN") != std::string::npos ||
        algorithm_name.find("DiskANN") != std::string::npos);
    
    if (is_cleann_diskann) {
        std::unordered_map<std::string, std::string> build_params;
        // Adjusted for 1M-scale I2I with ~95% target recall
        if (algorithm_name == "cleann" || algorithm_name == "CleANN" ||
            algorithm_name.find("CleANN") != std::string::npos) {
            // CleANN: balance between recall and performance (R=48, L=150 for ~95%)
            build_params["max_degree"] = "48";
            build_params["L"] = "150";
            build_params["R"] = "48";
        } else {
            // Other DiskANN variants
            build_params["max_degree"] = "64";
            build_params["L"] = "200";
            build_params["R"] = "64";
        }
        build_params["construction_threads"] = "64";
        build_params["efConstruction"] = "400";
        build_params["max_vectors"] = "10000000";
        adapter->set_parameters(build_params);
        std::cout << "✓ Set build params for I2I DiskANN variants (R=" << build_params["R"] << ", L=" << build_params["L"] << ")\n";
    }
    
    std::cout << "✓ Adapter: " << adapter->get_algorithm_name() 
              << " v" << adapter->get_algorithm_version() << "\n";
    
    // Load data
    std::cout << "\n🔄 Loading dataset...\n";
    size_t total_vectors_needed = initial_size + num_cycles * insert_size + num_queries;
    auto base_vectors = load_fbin(base_path, total_vectors_needed);
    
    results.dimension = base_vectors[0].size();
    std::cout << "✓ Loaded " << base_vectors.size() << " base vectors (" << results.dimension << "-dim)\n";
    
    // Sample queries from base vectors OUTSIDE the initial index range
    // Use a range FAR from both the index and insert pool to avoid similarity bias
    std::cout << "Sampling " << num_queries << " queries from vectors NOT in initial index or insert pool...\n";
    std::vector<std::vector<float>> query_vectors;
    std::mt19937 rng(42);
    
    // Sample from a range AFTER the insert pool to ensure independence
    // Index: [0, initial_size)
    // Insert pool: [initial_size, initial_size + num_cycles*insert_size)
    // Query range: [initial_size + num_cycles*insert_size, ...)
    size_t insert_pool_end = initial_size + num_cycles * insert_size;
    size_t query_start = insert_pool_end;
    size_t query_end = base_vectors.size();
    
    if (query_end - query_start < num_queries) {
        std::cerr << "⚠️  Not enough vectors after insert pool. Using insert pool range for queries.\n";
        std::cerr << "    WARNING: Some queries may be added to index during update cycles!\n";
        query_start = initial_size;
        query_end = std::min(base_vectors.size(), initial_size + num_cycles * insert_size);
    }
    
    std::uniform_int_distribution<size_t> dist(query_start, query_end - 1);
    
    std::unordered_set<size_t> query_ids;
    while (query_ids.size() < num_queries && query_ids.size() < (query_end - query_start)) {
        query_ids.insert(dist(rng));
    }
    
    for (size_t id : query_ids) {
        query_vectors.push_back(base_vectors[id]);
    }
    std::cout << "✓ Sampled " << query_vectors.size() << " query vectors from range [" 
              << query_start << ", " << query_end << ")\n";
    std::cout << "  Index range: [0, " << initial_size << ")\n";
    std::cout << "  Insert pool: [" << initial_size << ", " << insert_pool_end << ")\n";
    
    // Build initial index
    std::cout << "\n🏗️  Building initial index with " << initial_size << " vectors...\n";
    
    Dataset dataset;
    for (size_t i = 0; i < initial_size; ++i) {
        dataset.add_vector(Vector(base_vectors[i]));
    }
    
    auto build_start = std::chrono::high_resolution_clock::now();
    adapter->build_index(dataset);
    auto build_end = std::chrono::high_resolution_clock::now();
    results.build_time_sec = std::chrono::duration<double>(build_end - build_start).count();
    
    std::cout << "✅ Index built in " << std::fixed << std::setprecision(2) 
              << results.build_time_sec << "s\n";
    
    // Record initial memory usage
    auto initial_metrics = adapter->get_metrics();
    results.initial_memory_mb = initial_metrics.memory_usage_bytes / (1024.0 * 1024.0);
    std::cout << "💾 Initial memory usage: " << std::fixed << std::setprecision(1) 
              << results.initial_memory_mb << " MB\n";
    
    // Compute initial ground truth
    std::cout << "\n🎯 Computing ground truth and tuning ef_search...\n";
    std::unordered_set<size_t> active_ids;
    for (size_t i = 0; i < initial_size; ++i) {
        active_ids.insert(i);
    }
    
    auto ground_truth = compute_gt_bruteforce(query_vectors, base_vectors, active_ids, k);
    std::cout << "✓ Computed GT for " << ground_truth.size() << " queries\n";
    
    // Initial recall tuning
    std::unordered_set<size_t> deleted_ids;
    results.initial_ef_search = auto_tune_ef_search(
        adapter.get(), query_vectors, ground_truth, k, target_recall,
        deleted_ids, results.initial_recall, results.initial_qps);
    
    // Store the fixed ef_search for subsequent measurements
    int fixed_ef_search = results.initial_ef_search;
    
    std::cout << "  Initial: ef=" << results.initial_ef_search 
              << ", recall=" << std::fixed << std::setprecision(3) << results.initial_recall
              << ", QPS=" << std::fixed << std::setprecision(0) << results.initial_qps;
    if (results.initial_recall < target_recall) {
        std::cout << " (target " << (target_recall * 100) << "% not achievable)";
    }
    std::cout << "\n";
    std::cout << "  *** ef_search will be RE-TUNED in each cycle as GT changes ***\n";
    
    // Dynamic update cycles
    std::cout << "\n🔄 Starting dynamic operations (" << num_cycles << " cycles)...\n";
    
    size_t window_start = 0;
    size_t next_new_id = initial_size;
    
    for (size_t cycle = 0; cycle < num_cycles; ++cycle) {
        std::cout << "\n--- Cycle " << (cycle + 1) << "/" << num_cycles << " ---\n";
        
        // Delete phase
        std::cout << "Deleting " << delete_size << " vectors... ";
        std::vector<size_t> ids_to_delete;
        for (size_t i = 0; i < delete_size; ++i) {
            ids_to_delete.push_back(window_start + i);
        }
        
        // Reset distance computations before delete
        reset_distance_computations(adapter.get());
        long dist_before_delete = get_distance_computations(adapter.get());
        
        auto delete_start = std::chrono::high_resolution_clock::now();
        
        std::string algo_name = adapter->get_algorithm_name();
        if (algo_name == "Wolverine") {
            auto* wolverine_adapter = dynamic_cast<WolverineAdapter*>(adapter.get());
            if (wolverine_adapter) wolverine_adapter->batch_delete(ids_to_delete);
        } else if (algo_name == "HNSW") {
            auto* hnsw_adapter = dynamic_cast<HNSWAdapter*>(adapter.get());
            if (hnsw_adapter) hnsw_adapter->batch_delete(ids_to_delete);
        } else if (algo_name == "MN-RU") {
            auto* mnru_adapter = dynamic_cast<MNRUAdapter*>(adapter.get());
            if (mnru_adapter) mnru_adapter->batch_delete(ids_to_delete);
        }
#ifdef BUILD_GREATOR
        else if (algo_name == "Greator" || algo_name.find("Greator") != std::string::npos) {
            auto* greator_adapter = dynamic_cast<GreatorAdapter*>(adapter.get());
            if (greator_adapter) greator_adapter->batch_delete(ids_to_delete);
        }
#endif
#ifdef BUILD_IPDISKANN
        else if (algo_name == "IP-DiskANN" || algo_name.find("IP-DiskANN") != std::string::npos) {
            auto* ipdiskann_adapter = dynamic_cast<IPDiskANNAdapter*>(adapter.get());
            if (ipdiskann_adapter) ipdiskann_adapter->batch_delete(ids_to_delete);
        }
#endif
#ifdef BUILD_LMDISKANN
        else if (algo_name == "LM-DiskANN" || algo_name.find("LM-DiskANN") != std::string::npos) {
            auto* lmdiskann_adapter = dynamic_cast<LMDiskANNAdapter*>(adapter.get());
            if (lmdiskann_adapter) lmdiskann_adapter->batch_delete(ids_to_delete);
        }
#endif
#ifdef BUILD_CLEANN
        else if (algo_name == "CleANN" || algo_name.find("CleANN") != std::string::npos) {
            auto* cleann_adapter = dynamic_cast<CleANNAdapter*>(adapter.get());
            if (cleann_adapter) cleann_adapter->batch_delete(ids_to_delete);
        }
#endif
        else {
            // Multi-threaded delete for other algorithms
            parallel_delete(adapter.get(), ids_to_delete);
        }
        
        for (size_t id : ids_to_delete) {
            deleted_ids.insert(id);
            active_ids.erase(id);
        }
        window_start += delete_size;
        
        auto delete_end = std::chrono::high_resolution_clock::now();
        double delete_time = std::chrono::duration_cast<std::chrono::milliseconds>(delete_end - delete_start).count();
        results.cycle_delete_times_ms.push_back(delete_time);
        
        // Track delete distance computations
        long dist_after_delete = get_distance_computations(adapter.get());
        double avg_delete_dist = (dist_after_delete >= 0 && dist_before_delete >= 0) ? 
            static_cast<double>(dist_after_delete - dist_before_delete) / delete_size : -1;
        results.cycle_delete_dist_comps.push_back(avg_delete_dist);
        
        std::cout << "Done (" << std::fixed << std::setprecision(1) << delete_time << "ms";
        if (avg_delete_dist >= 0) std::cout << ", " << std::setprecision(0) << avg_delete_dist << " dist/del";
        std::cout << ")\n";
        
        // Insert phase (algo_name already defined above)
        bool use_parallel = supports_parallel_insert(algo_name);
        std::cout << "Inserting " << insert_size << " vectors (" 
                  << (use_parallel ? std::to_string(std::min(g_num_threads, (size_t)96)) + " threads" : "single-thread") 
                  << ")... " << std::flush;
        
        // Reset distance computations before insert
        reset_distance_computations(adapter.get());
        long dist_before_insert = get_distance_computations(adapter.get());
        
        auto insert_start = std::chrono::high_resolution_clock::now();
        
        // Use multi-threaded insert
        parallel_insert(adapter.get(), base_vectors, next_new_id, insert_size);
        
        // Update active_ids (single-threaded since set is not thread-safe)
        for (size_t i = 0; i < insert_size; ++i) {
            size_t vector_idx = next_new_id + i;
            if (vector_idx < base_vectors.size()) {
                active_ids.insert(vector_idx);
            }
        }
        next_new_id += insert_size;
        
        auto insert_end = std::chrono::high_resolution_clock::now();
        double insert_time = std::chrono::duration_cast<std::chrono::milliseconds>(insert_end - insert_start).count();
        results.cycle_insert_times_ms.push_back(insert_time);
        
        // Track insert distance computations
        long dist_after_insert = get_distance_computations(adapter.get());
        double avg_insert_dist = (dist_after_insert >= 0 && dist_before_insert >= 0) ? 
            static_cast<double>(dist_after_insert - dist_before_insert) / insert_size : -1;
        results.cycle_insert_dist_comps.push_back(avg_insert_dist);
        
        std::cout << "Done (" << std::fixed << std::setprecision(1) << insert_time << "ms";
        if (avg_insert_dist >= 0) std::cout << ", " << std::setprecision(0) << avg_insert_dist << " dist/ins";
        std::cout << ")\n";
        
        // Recompute GT with updated active set
        std::cout << "Recomputing GT... ";
        ground_truth = compute_gt_bruteforce(query_vectors, base_vectors, active_ids, k);
        std::cout << "Done\n";
        
        // Re-tune ef_search for each cycle since GT has changed due to deletions/insertions
        // This ensures we maintain target recall as the index evolves
        double cycle_recall = 0.0, cycle_qps = 0.0;
        int cycle_ef_search = auto_tune_ef_search(
            adapter.get(), query_vectors, ground_truth, k, target_recall,
            {}, cycle_recall, cycle_qps);  // Empty deleted set since GT is updated
        
        fixed_ef_search = cycle_ef_search;  // Update ef_search for next cycle
        
        // Measure recall and QPS at newly tuned ef_search
        double recall, qps;
        measure_at_ef(adapter.get(), query_vectors, ground_truth, k, fixed_ef_search,
                      {}, recall, qps);  // Empty deleted set since GT is updated
        
        results.cycle_recalls.push_back(recall);
        results.cycle_qps.push_back(qps);
        results.cycle_ef_search.push_back(fixed_ef_search);
        
        std::cout << "Recall: " << std::fixed << std::setprecision(3) << recall 
                  << ", QPS: " << std::fixed << std::setprecision(0) << qps
                  << " (ef=" << fixed_ef_search << " re-tuned)\n";
        
        // Degree statistics
        double avg_deg;
        int max_deg, min_deg;
        get_degree_stats(adapter.get(), avg_deg, max_deg, min_deg);
        results.avg_degrees.push_back(avg_deg);
        results.max_degrees.push_back(max_deg);
        results.min_degrees.push_back(min_deg);
        
        if (max_deg > 0) {
            std::cout << "Degree: avg=" << std::fixed << std::setprecision(1) << avg_deg
                      << ", max=" << max_deg << ", min=" << min_deg << "\n";
        }
        
        // Memory usage tracking
        auto cycle_metrics = adapter->get_metrics();
        double memory_mb = cycle_metrics.memory_usage_bytes / (1024.0 * 1024.0);
        results.cycle_memory_mb.push_back(memory_mb);
        std::cout << "💾 Memory: " << std::fixed << std::setprecision(1) << memory_mb << " MB\n";
    }
    
    return results;
}

// ============================================================================
// Main Benchmark Function (T2I)
// ============================================================================

BenchmarkResults run_laion_benchmark(
    const std::string& algorithm_name,
    const std::string& scenario,  // "T2I" or "I2I"
    const std::string& base_path,
    const std::string& query_path,
    const std::string& gt_path,
    size_t initial_size,
    size_t delete_size,
    size_t insert_size,
    size_t num_cycles,
    size_t num_queries,
    size_t k,
    double target_recall) {
    
    BenchmarkResults results;
    results.algorithm_name = algorithm_name;
    results.scenario = scenario;
    results.initial_size = initial_size;
    results.num_queries = num_queries;
    results.k = k;
    
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "LAION BENCHMARK: " << algorithm_name << " - " << scenario << " @ " 
              << (target_recall * 100) << "% target recall\n";
    std::cout << std::string(80, '=') << "\n";
    
    // Create adapter
    auto adapter = AdapterFactory::instance().create_adapter(algorithm_name);
    if (!adapter) {
        throw std::runtime_error("Failed to create adapter for " + algorithm_name);
    }
    
    // Set build parameters for CleANN/DiskANN (for T2I OOD scenario)
    if (algorithm_name == "cleann" || algorithm_name == "diskann" || 
        algorithm_name == "CleANN" || algorithm_name == "DiskANN" ||
        algorithm_name == "ipdiskann" || algorithm_name == "IPDiskANN" || algorithm_name == "ip-diskann" ||
        algorithm_name == "lmdiskann" || algorithm_name == "LMDiskANN" || algorithm_name == "lm-diskann" ||
        algorithm_name.find("CleANN") != std::string::npos ||
        algorithm_name.find("DiskANN") != std::string::npos) {
        std::unordered_map<std::string, std::string> build_params;
        // Adjusted for 1M-scale T2I with ~95% target recall
        if (algorithm_name == "cleann" || algorithm_name == "CleANN" ||
            algorithm_name.find("CleANN") != std::string::npos) {
            // CleANN: reduce L and R to get ~95% recall instead of 96-97%
            build_params["max_degree"] = "48";
            build_params["L"] = "150";
            build_params["R"] = "48";
        } else {
            // Other DiskANN variants
            build_params["max_degree"] = "64";
            build_params["L"] = "200";
            build_params["R"] = "64";
        }
        build_params["construction_threads"] = "64";
        build_params["efConstruction"] = "400";
        build_params["max_vectors"] = "10000000";
        adapter->set_parameters(build_params);
        std::cout << "✓ Set build params for T2I DiskANN variants (R=" << build_params["R"] << ", L=" << build_params["L"] << ")\n";
    }
    
    std::cout << "✓ Adapter: " << adapter->get_algorithm_name() 
              << " v" << adapter->get_algorithm_version() << "\n";
    
    // Load data
    std::cout << "\n🔄 Loading dataset...\n";
    auto base_vectors = load_fbin(base_path, initial_size + num_cycles * insert_size);
    auto query_vectors = load_fbin(query_path, num_queries);
    
    results.dimension = base_vectors[0].size();
    std::cout << "✓ Loaded " << base_vectors.size() << " base vectors (" << results.dimension << "-dim)\n";
    std::cout << "✓ Loaded " << query_vectors.size() << " query vectors\n";
    
    // Compute ground truth by brute force (don't use precomputed GT file which may be wrong)
    std::cout << "🔄 Computing ground truth by brute force...\n";
    std::unordered_set<size_t> initial_active_ids;
    for (size_t i = 0; i < initial_size; ++i) {
        initial_active_ids.insert(i);
    }
    auto ground_truth = compute_gt_bruteforce(query_vectors, base_vectors, initial_active_ids, k);
    std::cout << "✓ Computed GT for " << ground_truth.size() << " queries\n";
    
    // Build initial index
    std::cout << "\n🏗️  Building initial index with " << initial_size << " vectors...\n";
    
    std::vector<Vector> initial_vectors;
    for (size_t i = 0; i < initial_size; ++i) {
        initial_vectors.emplace_back(base_vectors[i]);
    }
    
    Dataset dataset;
    for (auto& v : initial_vectors) {
        dataset.add_vector(std::move(v));
    }
    
    auto build_start = std::chrono::high_resolution_clock::now();
    adapter->build_index(dataset);
    auto build_end = std::chrono::high_resolution_clock::now();
    results.build_time_sec = std::chrono::duration<double>(build_end - build_start).count();
    
    std::cout << "✅ Index built in " << std::fixed << std::setprecision(2) 
              << results.build_time_sec << "s\n";
    
    // Record initial memory usage
    auto initial_metrics = adapter->get_metrics();
    results.initial_memory_mb = initial_metrics.memory_usage_bytes / (1024.0 * 1024.0);
    std::cout << "💾 Initial memory usage: " << std::fixed << std::setprecision(1) 
              << results.initial_memory_mb << " MB\n";
    
    // Initial recall tuning
    std::cout << "\n🎯 Tuning ef_search for target recall...\n";
    std::unordered_set<size_t> deleted_ids;
    
    results.initial_ef_search = auto_tune_ef_search(
        adapter.get(), query_vectors, ground_truth, k, target_recall,
        deleted_ids, results.initial_recall, results.initial_qps);
    
    // Store the fixed ef_search for subsequent measurements
    int fixed_ef_search = results.initial_ef_search;
    
    std::cout << "  Initial: ef=" << results.initial_ef_search 
              << ", recall=" << std::fixed << std::setprecision(3) << results.initial_recall
              << ", QPS=" << std::fixed << std::setprecision(0) << results.initial_qps;
    if (results.initial_recall < target_recall) {
        std::cout << " (target " << (target_recall * 100) << "% not achievable)";
    }
    std::cout << "\n";
    std::cout << "  *** ef_search will be RE-TUNED in each cycle as GT changes ***\n";
    
    // Dynamic update cycles
    std::cout << "\n🔄 Starting dynamic operations (" << num_cycles << " cycles)...\n";
    
    size_t window_start = 0;
    size_t next_new_id = initial_size;
    
    // Track active IDs for GT recomputation
    std::unordered_set<size_t> active_ids = initial_active_ids;
    
    for (size_t cycle = 0; cycle < num_cycles; ++cycle) {
        std::cout << "\n--- Cycle " << (cycle + 1) << "/" << num_cycles << " ---\n";
        
        // Delete phase
        std::cout << "Deleting " << delete_size << " vectors... ";
        std::vector<size_t> ids_to_delete;
        for (size_t i = 0; i < delete_size; ++i) {
            ids_to_delete.push_back(window_start + i);
        }
        
        // Reset distance computations before delete
        reset_distance_computations(adapter.get());
        long dist_before_delete = get_distance_computations(adapter.get());
        
        auto delete_start = std::chrono::high_resolution_clock::now();
        
        std::string algo_name = adapter->get_algorithm_name();
        bool batch_deleted = false;
        if (algo_name == "Wolverine") {
            auto* wolverine_adapter = dynamic_cast<WolverineAdapter*>(adapter.get());
            if (wolverine_adapter) { wolverine_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        } else if (algo_name == "HNSW") {
            auto* hnsw_adapter = dynamic_cast<HNSWAdapter*>(adapter.get());
            if (hnsw_adapter) { hnsw_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        } else if (algo_name == "MN-RU") {
            auto* mnru_adapter = dynamic_cast<MNRUAdapter*>(adapter.get());
            if (mnru_adapter) { mnru_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#ifdef BUILD_GREATOR
        else if (algo_name == "Greator" || algo_name.find("Greator") != std::string::npos) {
            auto* greator_adapter = dynamic_cast<GreatorAdapter*>(adapter.get());
            if (greator_adapter) { greator_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#endif
#ifdef BUILD_IPDISKANN
        else if (algo_name == "IP-DiskANN" || algo_name.find("IP-DiskANN") != std::string::npos) {
            auto* ipdiskann_adapter = dynamic_cast<IPDiskANNAdapter*>(adapter.get());
            if (ipdiskann_adapter) { ipdiskann_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#endif
#ifdef BUILD_LMDISKANN
        else if (algo_name == "LM-DiskANN" || algo_name.find("LM-DiskANN") != std::string::npos) {
            auto* lmdiskann_adapter = dynamic_cast<LMDiskANNAdapter*>(adapter.get());
            if (lmdiskann_adapter) { lmdiskann_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#endif
#ifdef BUILD_CLEANN
        else if (algo_name == "CleANN" || algo_name.find("CleANN") != std::string::npos) {
            auto* cleann_adapter = dynamic_cast<CleANNAdapter*>(adapter.get());
            if (cleann_adapter) { cleann_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#endif
        if (!batch_deleted) {
            for (size_t id : ids_to_delete) {
                adapter->delete_vector(id);
            }
        }
        
        for (size_t id : ids_to_delete) {
            deleted_ids.insert(id);
            active_ids.erase(id);
        }
        window_start += delete_size;
        
        auto delete_end = std::chrono::high_resolution_clock::now();
        double delete_time = std::chrono::duration_cast<std::chrono::milliseconds>(delete_end - delete_start).count();
        results.cycle_delete_times_ms.push_back(delete_time);
        
        // Track delete distance computations
        long dist_after_delete = get_distance_computations(adapter.get());
        double avg_delete_dist = (dist_after_delete >= 0 && dist_before_delete >= 0) ? 
            static_cast<double>(dist_after_delete - dist_before_delete) / delete_size : -1;
        results.cycle_delete_dist_comps.push_back(avg_delete_dist);
        
        std::cout << "Done (" << std::fixed << std::setprecision(1) << delete_time << "ms";
        if (avg_delete_dist >= 0) std::cout << ", " << std::setprecision(0) << avg_delete_dist << " dist/del";
        std::cout << ")\n";
        
        // Insert phase (algo_name already defined above)
        bool use_parallel = supports_parallel_insert(algo_name);
        std::cout << "Inserting " << insert_size << " vectors (" 
                  << (use_parallel ? std::to_string(std::min(g_num_threads, (size_t)96)) + " threads" : "single-thread") 
                  << ")... " << std::flush;
        
        // Reset distance computations before insert
        reset_distance_computations(adapter.get());
        long dist_before_insert = get_distance_computations(adapter.get());
        
        auto insert_start = std::chrono::high_resolution_clock::now();
        
        // Use multi-threaded insert
        parallel_insert(adapter.get(), base_vectors, next_new_id, insert_size);
        
        // Update active_ids (single-threaded since set is not thread-safe)
        for (size_t i = 0; i < insert_size; ++i) {
            size_t vector_idx = next_new_id + i;
            if (vector_idx < base_vectors.size()) {
                active_ids.insert(vector_idx);
            }
        }
        next_new_id += insert_size;
        
        auto insert_end = std::chrono::high_resolution_clock::now();
        double insert_time = std::chrono::duration_cast<std::chrono::milliseconds>(insert_end - insert_start).count();
        results.cycle_insert_times_ms.push_back(insert_time);
        
        // Track insert distance computations
        long dist_after_insert = get_distance_computations(adapter.get());
        double avg_insert_dist = (dist_after_insert >= 0 && dist_before_insert >= 0) ? 
            static_cast<double>(dist_after_insert - dist_before_insert) / insert_size : -1;
        results.cycle_insert_dist_comps.push_back(avg_insert_dist);
        
        std::cout << "Done (" << std::fixed << std::setprecision(1) << insert_time << "ms";
        if (avg_insert_dist >= 0) std::cout << ", " << std::setprecision(0) << avg_insert_dist << " dist/ins";
        std::cout << ")\n";
        
        // Recompute GT with updated active set
        std::cout << "Recomputing GT... ";
        ground_truth = compute_gt_bruteforce(query_vectors, base_vectors, active_ids, k);
        std::cout << "Done\n";
        
        // Re-tune ef_search for each cycle since GT has changed due to deletions/insertions
        // This ensures we maintain target recall as the index evolves
        double cycle_recall = 0.0, cycle_qps = 0.0;
        int cycle_ef_search = auto_tune_ef_search(
            adapter.get(), query_vectors, ground_truth, k, target_recall,
            {}, cycle_recall, cycle_qps);  // Empty deleted set since GT is updated
        
        fixed_ef_search = cycle_ef_search;  // Update ef_search for next cycle
        
        // Measure recall and QPS at newly tuned ef_search
        double recall, qps;
        measure_at_ef(adapter.get(), query_vectors, ground_truth, k, fixed_ef_search,
                      {}, recall, qps);  // Empty deleted set since GT is updated
        
        results.cycle_recalls.push_back(recall);
        results.cycle_qps.push_back(qps);
        results.cycle_ef_search.push_back(fixed_ef_search);
        
        std::cout << "Recall: " << std::fixed << std::setprecision(3) << recall 
                  << ", QPS: " << std::fixed << std::setprecision(0) << qps
                  << " (ef=" << fixed_ef_search << " re-tuned)\n";
        
        // Degree statistics
        double avg_deg;
        int max_deg, min_deg;
        get_degree_stats(adapter.get(), avg_deg, max_deg, min_deg);
        results.avg_degrees.push_back(avg_deg);
        results.max_degrees.push_back(max_deg);
        results.min_degrees.push_back(min_deg);
        
        if (max_deg > 0) {
            std::cout << "Degree: avg=" << std::fixed << std::setprecision(1) << avg_deg
                      << ", max=" << max_deg << ", min=" << min_deg << "\n";
        }
        
        // Memory usage tracking
        auto cycle_metrics = adapter->get_metrics();
        double memory_mb = cycle_metrics.memory_usage_bytes / (1024.0 * 1024.0);
        results.cycle_memory_mb.push_back(memory_mb);
        std::cout << "💾 Memory: " << std::fixed << std::setprecision(1) << memory_mb << " MB\n";
    }
    
    return results;
}

// ============================================================================
// Print Results Summary
// ============================================================================

void print_results_summary(const std::vector<BenchmarkResults>& all_results) {
    std::cout << "\n" << std::string(100, '=') << "\n";
    std::cout << "LAION BENCHMARK SUMMARY\n";
    std::cout << std::string(100, '=') << "\n\n";
    
    // Group by scenario
    for (const auto& scenario : {"T2I", "I2I"}) {
        std::cout << "Scenario: " << scenario << " (" 
                  << (std::string(scenario) == "T2I" ? "OOD - Text to Image" : "In-distribution - Image to Image")
                  << ")\n";
        std::cout << std::string(80, '-') << "\n";
        
        std::cout << std::left << std::setw(15) << "Algorithm"
                  << std::right << std::setw(12) << "Init Recall"
                  << std::setw(12) << "Final Recall"
                  << std::setw(10) << "Init QPS"
                  << std::setw(10) << "Final QPS"
                  << std::setw(12) << "Avg Del(ms)"
                  << std::setw(12) << "Avg Ins(ms)"
                  << std::setw(12) << "Memory(MB)"
                  << "\n";
        std::cout << std::string(95, '-') << "\n";
        
        for (const auto& r : all_results) {
            if (r.scenario != scenario) continue;
            
            double final_recall = r.cycle_recalls.empty() ? r.initial_recall : r.cycle_recalls.back();
            double final_qps = r.cycle_qps.empty() ? r.initial_qps : r.cycle_qps.back();
            
            double avg_del = 0, avg_ins = 0, avg_mem = 0;
            for (double t : r.cycle_delete_times_ms) avg_del += t;
            for (double t : r.cycle_insert_times_ms) avg_ins += t;
            for (double m : r.cycle_memory_mb) avg_mem += m;
            if (!r.cycle_delete_times_ms.empty()) avg_del /= r.cycle_delete_times_ms.size();
            if (!r.cycle_insert_times_ms.empty()) avg_ins /= r.cycle_insert_times_ms.size();
            if (!r.cycle_memory_mb.empty()) avg_mem /= r.cycle_memory_mb.size();
            else avg_mem = r.initial_memory_mb;
            
            std::cout << std::left << std::setw(15) << r.algorithm_name
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(12) << r.initial_recall
                      << std::setw(12) << final_recall
                      << std::setprecision(0)
                      << std::setw(10) << r.initial_qps
                      << std::setw(10) << final_qps
                      << std::setprecision(1)
                      << std::setw(12) << avg_del
                      << std::setw(12) << avg_ins
                      << std::setw(12) << avg_mem
                      << "\n";
        }
        std::cout << "\n";
    }
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    // ====== LAION10M 配置 ======
    std::string laion_base = "/data/share/users/pqyin/data/laion400m"; // 如有需要可通过 --laion-path 指定
    std::string algorithm = "all";
    std::string scenario = "all";  // "T2I", "I2I", or "all"
    size_t initial_size = 1000000;      // 100万
    size_t delete_size = 500000;        // 每轮删除50万
    size_t insert_size = 500000;        // 每轮插入50万
    size_t num_cycles = 5;
    size_t num_queries = 10000;         // 查询1万
    size_t k = 10;
    double target_recall = 0.95;
    
    // Parse arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--algorithm" && i + 1 < argc) {
            algorithm = argv[++i];
        } else if (arg == "--scenario" && i + 1 < argc) {
            scenario = argv[++i];
        } else if (arg == "--initial-size" && i + 1 < argc) {
            initial_size = std::stoull(argv[++i]);
        } else if (arg == "--delete-size" && i + 1 < argc) {
            delete_size = std::stoull(argv[++i]);
        } else if (arg == "--insert-size" && i + 1 < argc) {
            insert_size = std::stoull(argv[++i]);
        } else if (arg == "--cycles" && i + 1 < argc) {
            num_cycles = std::stoull(argv[++i]);
        } else if (arg == "--queries" && i + 1 < argc) {
            num_queries = std::stoull(argv[++i]);
        } else if (arg == "--k" && i + 1 < argc) {
            k = std::stoull(argv[++i]);
        } else if (arg == "--target-recall" && i + 1 < argc) {
            target_recall = std::stod(argv[++i]);
        } else if (arg == "--laion-path" && i + 1 < argc) {
            laion_base = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            set_benchmark_threads(std::stoull(argv[++i]));
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "LAION-400M Benchmark Tool\n\n";
            std::cout << "Usage: " << argv[0] << " [options]\n\n";
            std::cout << "Options:\n";
            std::cout << "  --algorithm <name>     Algorithm to test (mnru/wolverine/hnsw/cleann/all)\n";
            std::cout << "  --scenario <type>      Scenario to test (T2I/I2I/all)\n";
            std::cout << "  --initial-size <n>     Initial index size (default: 100000)\n";
            std::cout << "  --delete-size <n>      Vectors to delete per cycle (default: 10000)\n";
            std::cout << "  --insert-size <n>      Vectors to insert per cycle (default: 10000)\n";
            std::cout << "  --cycles <n>           Number of update cycles (default: 5)\n";
            std::cout << "  --queries <n>          Number of queries (default: 1000)\n";
            std::cout << "  --k <n>                Number of neighbors (default: 10)\n";
            std::cout << "  --target-recall <r>    Target recall (default: 0.95)\n";
            std::cout << "  --laion-path <path>    Path to LAION dataset\n";
            std::cout << "  --threads <n>          Number of threads for parallel operations\n";
            return 0;
        }
    }
    
    std::cout << "============================================\n";
    std::cout << "LAION-400M Dynamic Update Benchmark\n";
    std::cout << "============================================\n";
    std::cout << "Configuration:\n";
    std::cout << "  Algorithm: " << algorithm << "\n";
    std::cout << "  Scenario: " << scenario << "\n";
    std::cout << "  LAION path: " << laion_base << "\n";
    std::cout << "  Initial size: " << initial_size << "\n";
    std::cout << "  Delete/Insert per cycle: " << delete_size << "/" << insert_size << "\n";
    std::cout << "  Number of cycles: " << num_cycles << "\n";
    std::cout << "  Number of queries: " << num_queries << "\n";
    std::cout << "  k: " << k << "\n";
    std::cout << "  Target recall: " << target_recall << "\n";
    std::cout << "============================================\n\n";
    
    // 固定使用 laion10m
    size_t total_vectors_needed = initial_size + num_cycles * insert_size + num_queries;
    std::string base_path = laion_base + "/base.10M.fbin";
    std::cout << "Using base.10M.fbin (need " << total_vectors_needed << " vectors)\n";
    std::string t2i_query_path = laion_base + "/laion_text_sample.fbin";
    std::string t2i_gt_path = laion_base + "/gt_1000_1M.bin";
    
    // For I2I, we'll sample queries from base and compute GT on-the-fly
    // Or use a subset of base as queries
    
    // Get available algorithms
    std::cout << "Available algorithms:\n";
    auto available = AdapterFactory::instance().get_available_algorithms();
    for (const auto& name : available) {
        std::cout << "  - " << name << "\n";
    }
    std::cout << "\n";
    
    // Determine which algorithms to run
    std::vector<std::string> algorithms_to_test;
    if (algorithm == "all") {
        // Use all available algorithms - HNSW-based always available
        algorithms_to_test = {"hnsw", "wolverine", "mnru"};
        
        // Add the DiskANN variant that was compiled (only one is available at a time)
#ifdef BUILD_GREATOR
        algorithms_to_test.push_back("greator");
#endif
#ifdef BUILD_IPDISKANN
        algorithms_to_test.push_back("ipdiskann");
#endif
#ifdef BUILD_LMDISKANN
        algorithms_to_test.push_back("lmdiskann");
#endif
#ifdef BUILD_CLEANN
        algorithms_to_test.push_back("cleann");
#endif
        
        std::cout << "Algorithms to test: ";
        for (const auto& a : algorithms_to_test) std::cout << a << " ";
        std::cout << "\n";
    } else {
        algorithms_to_test = {algorithm};
    }
    
    // Determine which scenarios to run
    std::vector<std::string> scenarios_to_test;
    if (scenario == "all") {
        scenarios_to_test = {"T2I", "I2I"};
    } else {
        scenarios_to_test = {scenario};
    }
    
    std::vector<BenchmarkResults> all_results;
    
    for (const auto& scen : scenarios_to_test) {
        for (const auto& algo : algorithms_to_test) {
            try {
                std::string query_path = t2i_query_path;
                std::string gt_path = t2i_gt_path;
                
                // For I2I, use different query source (case-insensitive comparison)
                std::string scen_upper = scen;
                std::transform(scen_upper.begin(), scen_upper.end(), scen_upper.begin(), ::toupper);
                
                if (scen_upper == "I2I") {
                    // For I2I, we sample queries from base and compute GT dynamically
                    // Using a separate I2I benchmark function
                    std::cout << "\n🔄 Running I2I benchmark (In-distribution)...\n";
                    
                    auto result = run_laion_i2i_benchmark(
                        algo, base_path,
                        initial_size, delete_size, insert_size, num_cycles,
                        num_queries, k, target_recall);
                    
                    all_results.push_back(result);
                    continue;
                }
                
                auto result = run_laion_benchmark(
                    algo, scen, base_path, query_path, gt_path,
                    initial_size, delete_size, insert_size, num_cycles,
                    num_queries, k, target_recall);
                
                all_results.push_back(result);
                
            } catch (const std::exception& e) {
                std::cerr << "❌ Failed " << algo << " (" << scen << "): " << e.what() << "\n";
            }
        }
    }
    
    // Print summary
    if (!all_results.empty()) {
        print_results_summary(all_results);
    }
    
    std::cout << "\n✅ LAION Benchmark completed!\n";
    return 0;
}
