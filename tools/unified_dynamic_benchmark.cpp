/**
 * Unified Dynamic Benchmark
 * 
 * A comprehensive benchmark tool that:
 * 1. Supports multiple datasets (SIFT, GIST, LAION)
 * 2. Tunes ef_search using binary search to achieve target recall (default 0.95)
 * 3. Tracks distance computations for all operations
 * 4. Provides detailed per-cycle statistics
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
#include <thread>
#include <mutex>
#include <atomic>
#include <sys/resource.h>

// Get current memory usage in MB
static double get_memory_usage_mb() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss / 1024.0;  // Convert KB to MB
}

#include "../include/vector_index_adapter.hpp"
#include "../adapters/hnsw/hnsw_adapter.hpp"
#include "../adapters/wolverine/wolverine_adapter.hpp"
#include "../adapters/mnru/mnru_adapter.hpp"

// DiskANN-based adapters are mutually exclusive
#ifdef BUILD_DISKANN
#include "../adapters/diskann/diskann_adapter.hpp"
#endif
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
// Configuration
// ============================================================================

struct BenchmarkConfig {
    std::string dataset_type = "sift";  // "sift", "gist", "laion"
    std::string dataset_path = "datasets/sift";
    std::string algorithm = "all";
    size_t initial_size = 1000000;
    size_t delete_size = 50000;
    size_t insert_size = 50000;
    size_t num_cycles = 10;
    size_t num_queries = 1000;
    size_t k = 10;
    double target_recall = 0.95;
    size_t num_threads = 32;  // Reduced from 96 to avoid overloading
    bool fix_recall = true;   // true = retune every cycle, false = initial tune only
};

// ============================================================================
// Data Loading
// ============================================================================

std::vector<std::vector<float>> load_fvecs(const std::string& filename, size_t max_vectors = 0) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    std::vector<std::vector<float>> vectors;
    int dimension;
    size_t count = 0;
    
    while (file.read(reinterpret_cast<char*>(&dimension), sizeof(int))) {
        if (max_vectors > 0 && count >= max_vectors) break;
        
        std::vector<float> vector(dimension);
        if (!file.read(reinterpret_cast<char*>(vector.data()), dimension * sizeof(float))) {
            break;
        }
        
        vectors.push_back(std::move(vector));
        count++;
        
        if (count % 100000 == 0) {
            std::cout << "  Loaded " << count << " vectors (dim=" << dimension << ")...\n";
        }
    }
    
    file.close();
    std::cout << "Loaded " << vectors.size() << " vectors from " << filename << "\n";
    return vectors;
}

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

// ============================================================================
// Ground Truth Computation
// ============================================================================

std::vector<std::vector<uint32_t>> compute_ground_truth(
    const std::vector<std::vector<float>>& queries,
    const std::unordered_map<size_t, std::vector<float>>& active_vectors,
    size_t k) {
    
    std::cout << "Computing ground truth (" << queries.size() << " queries, " 
              << active_vectors.size() << " vectors, k=" << k << ")... " << std::flush;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<uint32_t>> gt(queries.size());
    
    #pragma omp parallel for schedule(dynamic, 10)
    for (size_t q = 0; q < queries.size(); ++q) {
        std::vector<std::pair<float, size_t>> distances;
        distances.reserve(active_vectors.size());
        
        for (const auto& [id, vec] : active_vectors) {
            float dist = 0.0f;
            for (size_t d = 0; d < queries[q].size() && d < vec.size(); ++d) {
                float diff = queries[q][d] - vec[d];
                dist += diff * diff;
            }
            distances.push_back({dist, id});
        }
        
        std::partial_sort(distances.begin(), 
                          distances.begin() + std::min(k, distances.size()),
                          distances.end());
        
        gt[q].reserve(k);
        for (size_t i = 0; i < std::min(k, distances.size()); ++i) {
            gt[q].push_back(static_cast<uint32_t>(distances[i].second));
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    std::cout << "Done (" << std::fixed << std::setprecision(1) << elapsed << "s)\n";
    
    return gt;
}

// ============================================================================
// Recall Measurement
// ============================================================================

std::pair<double, double> measure_recall_qps(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<uint32_t>>& ground_truth,
    size_t k,
    int ef_search) {
    
    std::unordered_map<std::string, std::string> params;
    params["ef_search"] = std::to_string(ef_search);
    adapter->set_parameters(params);
    
    auto start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<uint32_t>> results(queries.size());
    for (size_t i = 0; i < queries.size(); ++i) {
        Vector query(queries[i]);
        auto result = adapter->search(query, k);
        for (size_t id : result.neighbors) {
            results[i].push_back(static_cast<uint32_t>(id));
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(end - start).count();
    
    // Calculate recall
    size_t total_found = 0;
    size_t total_expected = 0;
    for (size_t i = 0; i < results.size() && i < ground_truth.size(); ++i) {
        std::unordered_set<uint32_t> result_set(results[i].begin(), results[i].end());
        for (size_t j = 0; j < ground_truth[i].size() && j < k; ++j) {
            total_expected++;
            if (result_set.count(ground_truth[i][j])) {
                total_found++;
            }
        }
    }
    
    double recall = total_expected > 0 ? static_cast<double>(total_found) / total_expected : 0.0;
    double qps = queries.size() / elapsed;
    
    return {recall, qps};
}

// Binary search for ef_search to achieve target recall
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
    achieved_recall = 0.0;
    achieved_qps = 0.0;
    
    // Check if target is achievable
    auto [max_recall, max_qps] = measure_recall_qps(adapter, queries, ground_truth, k, hi);
    if (max_recall < target_recall) {
        std::cout << "  Warning: Target recall " << target_recall << " not achievable, max=" 
                  << std::fixed << std::setprecision(3) << max_recall << "\n";
        achieved_recall = max_recall;
        achieved_qps = max_qps;
        return hi;
    }
    
    // Binary search
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        auto [recall, qps] = measure_recall_qps(adapter, queries, ground_truth, k, mid);
        
        if (recall >= target_recall) {
            hi = mid;
            best_ef = mid;
            achieved_recall = recall;
            achieved_qps = qps;
        } else {
            lo = mid + 1;
        }
    }
    
    // Final measurement
    auto [final_recall, final_qps] = measure_recall_qps(adapter, queries, ground_truth, k, best_ef);
    achieved_recall = final_recall;
    achieved_qps = final_qps;
    
    return best_ef;
}

// ============================================================================
// Distance Computation Tracking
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
    return -1;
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
// Batch Delete with Consolidation
// ============================================================================

void batch_delete(VectorIndexAdapter* adapter, const std::vector<size_t>& ids) {
    std::string algo_name = adapter->get_algorithm_name();
    
    if (algo_name == "Wolverine") {
        if (auto* w = dynamic_cast<WolverineAdapter*>(adapter)) {
            w->batch_delete(ids);
            return;
        }
    } else if (algo_name == "HNSW") {
        if (auto* h = dynamic_cast<HNSWAdapter*>(adapter)) {
            h->batch_delete(ids);
            return;
        }
    } else if (algo_name == "MN-RU") {
        if (auto* m = dynamic_cast<MNRUAdapter*>(adapter)) {
            m->batch_delete(ids);
            return;
        }
    }
#ifdef BUILD_GREATOR
    else if (algo_name.find("Greator") != std::string::npos) {
        if (auto* g = dynamic_cast<GreatorAdapter*>(adapter)) {
            g->batch_delete(ids);
            return;
        }
    }
#endif
#ifdef BUILD_IPDISKANN
    else if (algo_name.find("IP-DiskANN") != std::string::npos) {
        if (auto* i = dynamic_cast<IPDiskANNAdapter*>(adapter)) {
            i->batch_delete(ids);
            return;
        }
    }
#endif
#ifdef BUILD_LMDISKANN
    else if (algo_name.find("LM-DiskANN") != std::string::npos) {
        if (auto* l = dynamic_cast<LMDiskANNAdapter*>(adapter)) {
            l->batch_delete(ids);
            return;
        }
    }
#endif
#ifdef BUILD_CLEANN
    else if (algo_name == "CleANN") {
        if (auto* c = dynamic_cast<CleANNAdapter*>(adapter)) {
            c->batch_delete(ids);
            return;
        }
    }
#endif
#ifdef BUILD_DISKANN
    else if (algo_name == "DiskANN v2.0" || algo_name.find("DiskANN") != std::string::npos) {
        if (auto* d = dynamic_cast<DiskANNAdapter*>(adapter)) {
            d->batch_delete(ids);
            return;
        }
    }
#endif
    
    // Fallback to individual deletes
    for (size_t id : ids) {
        adapter->delete_vector(id);
    }
}

// ============================================================================
// Multi-threaded Insert
// ============================================================================

void parallel_insert(VectorIndexAdapter* adapter,
                     const std::vector<std::vector<float>>& vectors,
                     size_t start_id, size_t count,
                     std::unordered_map<size_t, std::vector<float>>& active_vectors,
                     size_t num_threads = 96) {
    
    if (count == 0) return;
    if (num_threads > count) num_threads = count;
    
    std::mutex active_mutex;
    std::vector<std::thread> threads;
    size_t chunk_size = count / num_threads;
    
    for (size_t t = 0; t < num_threads; ++t) {
        size_t t_start = t * chunk_size;
        size_t t_end = (t == num_threads - 1) ? count : (t + 1) * chunk_size;
        
        threads.emplace_back([adapter, &vectors, &active_vectors, &active_mutex, 
                              start_id, t_start, t_end]() {
            for (size_t i = t_start; i < t_end; ++i) {
                size_t id = start_id + i;
                size_t vec_idx = id % vectors.size();  // Cycle through vectors
                Vector new_vector(vectors[vec_idx]);
                adapter->insert_vector(new_vector, id);
                
                std::lock_guard<std::mutex> lock(active_mutex);
                active_vectors[id] = vectors[vec_idx];
            }
        });
    }
    
    for (auto& t : threads) {
        t.join();
    }
}

// ============================================================================
// Main Benchmark
// ============================================================================

struct CycleResult {
    double delete_time_ms;
    double insert_time_ms;
    double recall;
    double qps;
    int ef_search;
    long dist_per_delete;
    long dist_per_insert;
    double avg_degree;
    int max_degree;
    int min_degree;
    double memory_mb;
};

void run_benchmark(const BenchmarkConfig& config) {
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "UNIFIED DYNAMIC BENCHMARK\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << "Dataset: " << config.dataset_type << " (" << config.dataset_path << ")\n";
    std::cout << "Algorithm: " << config.algorithm << "\n";
    std::cout << "Initial size: " << config.initial_size << "\n";
    std::cout << "Delete/Insert per cycle: " << config.delete_size << "/" << config.insert_size << "\n";
    std::cout << "Cycles: " << config.num_cycles << "\n";
    std::cout << "Target recall: " << std::fixed << std::setprecision(2) << config.target_recall << "\n";
    std::cout << "Recall mode: " << (config.fix_recall ? "fix (retune every cycle)" : "initial (tune once)") << "\n";
    std::cout << std::string(80, '=') << "\n\n";
    
    // Load dataset
    std::vector<std::vector<float>> base_vectors;
    std::vector<std::vector<float>> query_vectors;
    
    if (config.dataset_type == "sift") {
        base_vectors = load_fvecs(config.dataset_path + "/sift_base.fvecs", config.initial_size + config.num_cycles * config.insert_size);
        query_vectors = load_fvecs(config.dataset_path + "/sift_query.fvecs", config.num_queries);
    } else if (config.dataset_type == "gist") {
        base_vectors = load_fvecs(config.dataset_path + "/gist_base.fvecs", config.initial_size + config.num_cycles * config.insert_size);
        query_vectors = load_fvecs(config.dataset_path + "/gist_query.fvecs", config.num_queries);
    } else if (config.dataset_type == "laion") {
        base_vectors = load_fbin(config.dataset_path + "/base.1M.fbin", config.initial_size + config.num_cycles * config.insert_size);
        // Sample queries from base for I2I scenario
        query_vectors.resize(config.num_queries);
        std::mt19937 rng(42);
        std::uniform_int_distribution<size_t> dist(0, std::min(base_vectors.size(), config.initial_size) - 1);
        for (size_t i = 0; i < config.num_queries; ++i) {
            query_vectors[i] = base_vectors[dist(rng)];
        }
    } else {
        throw std::runtime_error("Unknown dataset type: " + config.dataset_type);
    }
    
    if (base_vectors.empty()) {
        throw std::runtime_error("Failed to load base vectors");
    }
    
    size_t dim = base_vectors[0].size();
    std::cout << "✓ Loaded " << base_vectors.size() << " base vectors (" << dim << "-dim)\n";
    std::cout << "✓ Loaded " << query_vectors.size() << " query vectors\n\n";
    
    // Get available algorithms
    auto available = AdapterFactory::instance().get_available_algorithms();
    std::vector<std::string> algorithms_to_test;
    
    if (config.algorithm == "all") {
        algorithms_to_test = available;
    } else {
        algorithms_to_test.push_back(config.algorithm);
    }
    
    std::cout << "Available algorithms: ";
    for (const auto& a : available) std::cout << a << " ";
    std::cout << "\n\n";
    
    // Results storage
    std::vector<std::pair<std::string, std::vector<CycleResult>>> all_results;
    
    // Run benchmark for each algorithm
    for (const auto& algo_name : algorithms_to_test) {
        std::cout << "\n" << std::string(70, '-') << "\n";
        std::cout << "Testing: " << algo_name << "\n";
        std::cout << std::string(70, '-') << "\n";
        
        try {
            auto adapter = AdapterFactory::instance().create_adapter(algo_name);
            if (!adapter) {
                std::cout << "❌ Failed to create adapter for " << algo_name << "\n";
                continue;
            }
            
            std::cout << "✓ Adapter: " << adapter->get_algorithm_name() 
                      << " v" << adapter->get_algorithm_version() << "\n";
            
            // Track active vectors
            std::unordered_map<size_t, std::vector<float>> active_vectors;
            
            // Build initial index
            std::cout << "\n🏗️  Building initial index with " << config.initial_size << " vectors...\n";
            
            Dataset initial_dataset;
            for (size_t i = 0; i < config.initial_size && i < base_vectors.size(); ++i) {
                initial_dataset.add_vector(Vector(base_vectors[i]));
                active_vectors[i] = base_vectors[i];
            }
            
            auto build_start = std::chrono::high_resolution_clock::now();
            adapter->build_index(initial_dataset);
            auto build_end = std::chrono::high_resolution_clock::now();
            double build_time = std::chrono::duration<double>(build_end - build_start).count();
            
            std::cout << "✅ Index built in " << std::fixed << std::setprecision(2) << build_time << "s\n";
            
            // Compute initial ground truth and tune ef_search
            std::cout << "\n🎯 Tuning ef_search for target recall " << config.target_recall << "...\n";
            auto initial_gt = compute_ground_truth(query_vectors, active_vectors, config.k);
            
            double init_recall, init_qps;
            int init_ef = tune_ef_for_recall(adapter.get(), query_vectors, initial_gt, 
                                              config.k, config.target_recall, init_recall, init_qps);
            
            std::cout << "✓ Initial: ef=" << init_ef << ", recall=" << std::fixed << std::setprecision(3) 
                      << init_recall << ", QPS=" << std::fixed << std::setprecision(0) << init_qps << "\n";
            
            // Dynamic operations
            std::cout << "\n🔄 Starting dynamic operations (" << config.num_cycles << " cycles)...\n";
            
            std::vector<CycleResult> cycle_results;
            size_t window_start = 0;
            size_t next_new_id = config.initial_size;
            
            for (size_t cycle = 1; cycle <= config.num_cycles; ++cycle) {
                std::cout << "\n--- Cycle " << cycle << "/" << config.num_cycles << " ---\n";
                
                CycleResult result;
                
                // Delete
                std::vector<size_t> ids_to_delete;
                for (size_t i = 0; i < config.delete_size; ++i) {
                    ids_to_delete.push_back(window_start + i);
                }
                
                reset_distance_computations(adapter.get());
                
                auto del_start = std::chrono::high_resolution_clock::now();
                batch_delete(adapter.get(), ids_to_delete);
                auto del_end = std::chrono::high_resolution_clock::now();
                
                long del_dist = get_distance_computations(adapter.get());
                result.delete_time_ms = std::chrono::duration<double, std::milli>(del_end - del_start).count();
                result.dist_per_delete = del_dist > 0 ? del_dist / static_cast<long>(config.delete_size) : 0;
                
                // Remove from active vectors
                for (size_t id : ids_to_delete) {
                    active_vectors.erase(id);
                }
                window_start += config.delete_size;
                
                std::cout << "Delete: " << std::fixed << std::setprecision(1) << result.delete_time_ms 
                          << "ms, " << result.dist_per_delete << " dist/del\n";
                
                // Insert
                reset_distance_computations(adapter.get());
                
                auto ins_start = std::chrono::high_resolution_clock::now();
                parallel_insert(adapter.get(), base_vectors, next_new_id, config.insert_size,
                               active_vectors, config.num_threads);
                auto ins_end = std::chrono::high_resolution_clock::now();
                
                long ins_dist = get_distance_computations(adapter.get());
                result.insert_time_ms = std::chrono::duration<double, std::milli>(ins_end - ins_start).count();
                result.dist_per_insert = ins_dist > 0 ? ins_dist / static_cast<long>(config.insert_size) : 0;
                
                next_new_id += config.insert_size;
                
                std::cout << "Insert: " << std::fixed << std::setprecision(1) << result.insert_time_ms 
                          << "ms, " << result.dist_per_insert << " dist/ins\n";
                
                // Recompute GT and measure
                auto gt = compute_ground_truth(query_vectors, active_vectors, config.k);
                
                // Tune ef_search based on mode
                double recall, qps;
                if (config.fix_recall) {
                    // Fix mode: re-tune every cycle
                    result.ef_search = tune_ef_for_recall(adapter.get(), query_vectors, gt,
                                                           config.k, config.target_recall, recall, qps);
                } else {
                    // Initial mode: use initial ef, just measure
                    result.ef_search = init_ef;
                    std::tie(recall, qps) = measure_recall_qps(adapter.get(), query_vectors, gt, config.k, init_ef);
                }
                result.recall = recall;
                result.qps = qps;
                
                std::cout << "Recall: " << std::fixed << std::setprecision(3) << recall 
                          << " @ ef=" << result.ef_search << ", QPS=" << std::fixed << std::setprecision(0) << qps << "\n";
                
                // Get degree stats
                auto stats = adapter->get_degree_stats();
                result.avg_degree = stats.avg_degree;
                result.max_degree = static_cast<int>(stats.max_degree);
                result.min_degree = static_cast<int>(stats.min_degree);
                
                // Record memory usage
                result.memory_mb = get_memory_usage_mb();
                std::cout << "Memory: " << std::fixed << std::setprecision(1) << result.memory_mb << " MB\n";
                
                cycle_results.push_back(result);
            }
            
            all_results.push_back({algo_name, cycle_results});
            
            std::cout << "\n✅ Completed " << algo_name << "\n";
            
        } catch (const std::exception& e) {
            std::cout << "❌ Error: " << e.what() << "\n";
        }
    }
    
    // Print summary
    std::cout << "\n" << std::string(100, '=') << "\n";
    std::cout << "BENCHMARK SUMMARY - " << config.dataset_type << " @ " 
              << std::fixed << std::setprecision(0) << (config.target_recall * 100) << "% target recall\n";
    std::cout << std::string(100, '=') << "\n\n";
    
    std::cout << std::left << std::setw(15) << "Algorithm"
              << std::right << std::setw(12) << "Avg Recall"
              << std::setw(10) << "Avg QPS"
              << std::setw(12) << "Avg Del(ms)"
              << std::setw(12) << "Avg Ins(ms)"
              << std::setw(12) << "Dist/Del"
              << std::setw(12) << "Dist/Ins"
              << std::setw(10) << "Avg Deg"
              << std::setw(12) << "Memory(MB)" << "\n";
    std::cout << std::string(110, '-') << "\n";
    
    for (const auto& [algo, results] : all_results) {
        if (results.empty()) continue;
        
        double avg_recall = 0, avg_qps = 0, avg_del = 0, avg_ins = 0;
        double avg_dist_del = 0, avg_dist_ins = 0, avg_deg = 0;
        double last_memory = 0;
        
        for (const auto& r : results) {
            avg_recall += r.recall;
            avg_qps += r.qps;
            avg_del += r.delete_time_ms;
            avg_ins += r.insert_time_ms;
            avg_dist_del += r.dist_per_delete;
            avg_dist_ins += r.dist_per_insert;
            avg_deg += r.avg_degree;
            last_memory = r.memory_mb;
        }
        
        size_t n = results.size();
        avg_recall /= n; avg_qps /= n; avg_del /= n; avg_ins /= n;
        avg_dist_del /= n; avg_dist_ins /= n; avg_deg /= n;
        
        std::cout << std::left << std::setw(15) << algo
                  << std::right << std::fixed << std::setprecision(3) << std::setw(12) << avg_recall
                  << std::setprecision(0) << std::setw(10) << avg_qps
                  << std::setprecision(1) << std::setw(12) << avg_del
                  << std::setw(12) << avg_ins
                  << std::setprecision(0) << std::setw(12) << avg_dist_del
                  << std::setw(12) << avg_dist_ins
                  << std::setprecision(2) << std::setw(10) << avg_deg
                  << std::setprecision(1) << std::setw(12) << last_memory << "\n";
    }
    
    std::cout << std::string(110, '=') << "\n";
    
    // Print detailed per-cycle results
    std::cout << "\nDETAILED PER-CYCLE RESULTS:\n";
    for (const auto& [algo, results] : all_results) {
        if (results.empty()) continue;
        
        std::cout << "\n" << algo << ":\n";
        std::cout << "Cycle | Recall | QPS    | ef  | Del(ms) | Ins(ms) | Dist/Del | Dist/Ins | AvgDeg | Mem(MB)\n";
        std::cout << "------|--------|--------|-----|---------|---------|----------|----------|--------|--------\n";
        
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            std::cout << std::setw(5) << (i + 1) << " | "
                      << std::fixed << std::setprecision(3) << std::setw(6) << r.recall << " | "
                      << std::setprecision(0) << std::setw(6) << r.qps << " | "
                      << std::setw(3) << r.ef_search << " | "
                      << std::setprecision(1) << std::setw(7) << r.delete_time_ms << " | "
                      << std::setw(7) << r.insert_time_ms << " | "
                      << std::setprecision(0) << std::setw(8) << r.dist_per_delete << " | "
                      << std::setw(8) << r.dist_per_insert << " | "
                      << std::setprecision(2) << std::setw(6) << r.avg_degree << " | "
                      << std::setprecision(1) << std::setw(6) << r.memory_mb << "\n";
        }
    }
    
    std::cout << "\n✅ Benchmark completed!\n";
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
    BenchmarkConfig config;
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dataset" && i + 1 < argc) {
            config.dataset_type = argv[++i];
        } else if (arg == "--dataset-path" && i + 1 < argc) {
            config.dataset_path = argv[++i];
        } else if (arg == "--algorithm" && i + 1 < argc) {
            config.algorithm = argv[++i];
        } else if (arg == "--initial-size" && i + 1 < argc) {
            config.initial_size = std::stoull(argv[++i]);
        } else if (arg == "--delete-size" && i + 1 < argc) {
            config.delete_size = std::stoull(argv[++i]);
        } else if (arg == "--insert-size" && i + 1 < argc) {
            config.insert_size = std::stoull(argv[++i]);
        } else if (arg == "--cycles" && i + 1 < argc) {
            config.num_cycles = std::stoull(argv[++i]);
        } else if (arg == "--queries" && i + 1 < argc) {
            config.num_queries = std::stoull(argv[++i]);
        } else if (arg == "--k" && i + 1 < argc) {
            config.k = std::stoull(argv[++i]);
        } else if (arg == "--target-recall" && i + 1 < argc) {
            config.target_recall = std::stod(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            config.num_threads = std::stoull(argv[++i]);
        } else if (arg == "--fix-recall") {
            config.fix_recall = true;
        } else if (arg == "--initial-recall") {
            config.fix_recall = false;
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Unified Dynamic Benchmark\n";
            std::cout << "Usage: " << argv[0] << " [options]\n\n";
            std::cout << "Options:\n";
            std::cout << "  --dataset <type>        Dataset type: sift, gist, laion (default: sift)\n";
            std::cout << "  --dataset-path <path>   Path to dataset directory\n";
            std::cout << "  --algorithm <name>      Algorithm to test, or 'all' (default: all)\n";
            std::cout << "  --initial-size <n>      Initial index size (default: 1000000)\n";
            std::cout << "  --delete-size <n>       Vectors to delete per cycle (default: 50000)\n";
            std::cout << "  --insert-size <n>       Vectors to insert per cycle (default: 50000)\n";
            std::cout << "  --cycles <n>            Number of update cycles (default: 10)\n";
            std::cout << "  --queries <n>           Number of queries (default: 1000)\n";
            std::cout << "  --k <n>                 k for recall@k (default: 10)\n";
            std::cout << "  --target-recall <f>     Target recall 0.0-1.0 (default: 0.95)\n";
            std::cout << "  --threads <n>           Number of threads for insert (default: 32)\n";
            std::cout << "  --fix-recall            Retune ef_search every cycle (default)\n";
            std::cout << "  --initial-recall        Tune ef_search only at start\n";
            return 0;
        }
    }
    
    // Set default paths based on dataset type
    if (config.dataset_path == "datasets/sift") {
        if (config.dataset_type == "gist") {
            config.dataset_path = "datasets/gist";
        } else if (config.dataset_type == "laion") {
            config.dataset_path = "/data/share/users/pqyin/data/laion400m";
        }
    }
    
    try {
        run_benchmark(config);
    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}


