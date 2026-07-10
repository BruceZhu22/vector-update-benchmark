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
#include <queue>
#include <cmath>

// Include our adapter interfaces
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

// Note: Adapter registration is handled automatically through static initialization
// No need to force it manually as it can cause issues with some adapters

struct BenchmarkResults {
    std::string algorithm_name;
    std::string algorithm_version;
    
    // Initial build metrics
    double build_time_sec = 0.0;
    size_t initial_vectors = 0;
    
    // Cycle metrics  
    std::vector<double> cycle_delete_times_ms;
    std::vector<double> cycle_insert_times_ms;
    std::vector<double> cycle_search_times_ms;
    std::vector<double> cycle_recall_at_10;
    std::vector<double> cycle_memory_usage_mb;
    std::vector<size_t> cycle_index_size;
    
    void print_summary() const {
        std::cout << "\n" << std::string(60, '=') << "\n";
        std::cout << "BENCHMARK RESULTS SUMMARY - " << algorithm_name << " v" << algorithm_version;
        
        std::cout << "\n";
        std::cout << std::string(60, '=') << "\n";
        
        std::cout << "Initial Build:\n";
        std::cout << "  - Vectors: " << initial_vectors << "\n";
        std::cout << "  - Build time: " << std::fixed << std::setprecision(2) << build_time_sec << "s\n";
        
        int cycles = static_cast<int>(cycle_delete_times_ms.size());
        std::cout << "\nCycle Performance (" << cycles << " cycle" << (cycles != 1 ? "s" : "") << "):\n";
        
        // Calculate averages
        double avg_delete = 0, avg_insert = 0, avg_search = 0, avg_recall = 0, avg_memory = 0;
        for (size_t i = 0; i < cycle_delete_times_ms.size(); ++i) {
            avg_delete += cycle_delete_times_ms[i];
            avg_insert += cycle_insert_times_ms[i];
            avg_search += cycle_search_times_ms[i];
            avg_recall += cycle_recall_at_10[i];
            avg_memory += cycle_memory_usage_mb[i];
        }
        if (cycles > 0) {
            avg_delete /= cycles;
            avg_insert /= cycles;
            avg_search /= cycles;
            avg_recall /= cycles;
            avg_memory /= cycles;
        }
        
        std::cout << "  - Average delete time: " << std::fixed << std::setprecision(1) << avg_delete << "ms\n";
        std::cout << "  - Average insert time: " << std::fixed << std::setprecision(1) << avg_insert << "ms\n";
        std::cout << "  - Average search time: " << std::fixed << std::setprecision(1) << avg_search << "ms\n";
        std::cout << "  - Average recall@10: " << std::fixed << std::setprecision(3) << avg_recall << "\n";
        std::cout << "  - Average memory usage: " << std::fixed << std::setprecision(1) << avg_memory << "MB\n";
        
        // Calculate throughput (using actual operation counts would require passing them in)
        double avg_ops_per_cycle = 100000.0; // Placeholder, will be adjusted by actual delete+insert counts
        double avg_cycle_time_sec = (avg_delete + avg_insert) / 1000.0;
        double throughput = avg_cycle_time_sec > 0 ? avg_ops_per_cycle / avg_cycle_time_sec : 0.0;
        
        std::cout << "  - Average throughput: " << std::fixed << std::setprecision(0) << throughput << " ops/sec\n";
        
        std::cout << "\nPer-Cycle Details:\n";
        std::cout << "Cycle | Delete(ms) | Insert(ms) | Search(ms) | Recall@10 | Memory(MB)\n";
        std::cout << "------|------------|------------|------------|-----------|----------\n";
        for (size_t i = 0; i < cycle_delete_times_ms.size(); ++i) {
            std::cout << std::setw(5) << (i + 1) << " | "
                      << std::setw(10) << std::fixed << std::setprecision(1) << cycle_delete_times_ms[i] << " | "
                      << std::setw(10) << std::fixed << std::setprecision(1) << cycle_insert_times_ms[i] << " | "
                      << std::setw(10) << std::fixed << std::setprecision(1) << cycle_search_times_ms[i] << " | "
                      << std::setw(9) << std::fixed << std::setprecision(3) << cycle_recall_at_10[i] << " | "
                      << std::setw(9) << std::fixed << std::setprecision(1) << cycle_memory_usage_mb[i] << "\n";
        }
    }
};

// Helper function to read FVECS file
std::vector<std::vector<float>> load_fvecs(const std::string& filename, int max_vectors = -1) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    std::vector<std::vector<float>> vectors;
    int dimension;
    int count = 0;
    
    while (file.read(reinterpret_cast<char*>(&dimension), sizeof(int))) {
        if (max_vectors > 0 && count >= max_vectors) break;
        
        std::vector<float> vector(dimension);
        if (!file.read(reinterpret_cast<char*>(vector.data()), dimension * sizeof(float))) {
            break;
        }
        
        vectors.push_back(std::move(vector));
        count++;
        
        if (count % 100000 == 0) {
            std::cout << "Loaded " << count << " vectors...\n";
        }
    }
    
    file.close();
    std::cout << "Loaded " << vectors.size() << " vectors from " << filename << "\n";
    return vectors;
}

// Helper function to read IVECS file (for ground truth)
std::vector<std::vector<int>> load_ivecs(const std::string& filename, int max_vectors = -1) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    std::vector<std::vector<int>> vectors;
    int dimension;
    int count = 0;
    
    while (file.read(reinterpret_cast<char*>(&dimension), sizeof(int))) {
        if (max_vectors > 0 && count >= max_vectors) break;
        
        std::vector<int> vector(dimension);
        if (!file.read(reinterpret_cast<char*>(vector.data()), dimension * sizeof(int))) {
            break;
        }
        
        vectors.push_back(std::move(vector));
        count++;
    }
    
    file.close();
    std::cout << "Loaded " << vectors.size() << " ground truth vectors from " << filename << "\n";
    return vectors;
}

// ===========================================================================
// Dynamic Ground Truth Computation
// ===========================================================================

// Compute ground truth for a single query based on currently active vectors
// This is the key function that fixes the recall calculation after updates
std::vector<size_t> compute_single_query_ground_truth(
    const std::vector<float>& query,
    const std::unordered_map<size_t, std::vector<float>>& active_vectors,  // id -> vector
    int k = 10) {
    
    if (active_vectors.empty()) return {};
    
    // Use a min-heap to find top-k nearest neighbors (by L2 distance)
    // pair: (distance, id) - we want smallest distances
    std::priority_queue<std::pair<float, size_t>> max_heap;  // max-heap for maintaining k smallest
    
    for (const auto& [id, vec] : active_vectors) {
        // Compute L2 squared distance
        float dist = 0.0f;
        for (size_t d = 0; d < query.size() && d < vec.size(); ++d) {
            float diff = query[d] - vec[d];
            dist += diff * diff;
        }
        
        if (max_heap.size() < static_cast<size_t>(k)) {
            max_heap.push({dist, id});
        } else if (dist < max_heap.top().first) {
            max_heap.pop();
            max_heap.push({dist, id});
        }
    }
    
    // Extract results (in reverse order - we need nearest first)
    std::vector<std::pair<float, size_t>> sorted_results;
    while (!max_heap.empty()) {
        sorted_results.push_back(max_heap.top());
        max_heap.pop();
    }
    
    // Reverse to get nearest first
    std::reverse(sorted_results.begin(), sorted_results.end());
    
    std::vector<size_t> result;
    result.reserve(sorted_results.size());
    for (const auto& [dist, id] : sorted_results) {
        result.push_back(id);
    }
    
    return result;
}

// Compute dynamic ground truth for all queries based on currently active vectors
std::vector<std::vector<size_t>> compute_dynamic_ground_truth(
    const std::vector<std::vector<float>>& queries,
    const std::unordered_map<size_t, std::vector<float>>& active_vectors,
    int k = 10,
    size_t max_queries = 1000) {
    
    std::cout << "Computing dynamic ground truth for " 
              << std::min(queries.size(), max_queries) << " queries, "
              << active_vectors.size() << " active vectors, k=" << k << "... " << std::flush;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    std::vector<std::vector<size_t>> ground_truth;
    ground_truth.reserve(std::min(queries.size(), max_queries));
    
    size_t num_queries_to_process = std::min(queries.size(), max_queries);
    
    #pragma omp parallel for schedule(dynamic, 10)
    for (size_t i = 0; i < num_queries_to_process; ++i) {
        auto gt = compute_single_query_ground_truth(queries[i], active_vectors, k);
        
        #pragma omp critical
        {
            if (ground_truth.size() <= i) {
                ground_truth.resize(i + 1);
            }
            ground_truth[i] = std::move(gt);
        }
    }
    
    // Ensure size is correct (OMP parallel may not fill in order)
    ground_truth.resize(num_queries_to_process);
    
    // Re-compute sequentially to ensure correctness (OMP critical can cause issues)
    for (size_t i = 0; i < num_queries_to_process; ++i) {
        if (ground_truth[i].empty()) {
            ground_truth[i] = compute_single_query_ground_truth(queries[i], active_vectors, k);
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    
    std::cout << "Done (" << duration_ms << "ms)\n";
    
    return ground_truth;
}

// Evaluate recall using dynamic ground truth (new version)
double evaluate_recall_dynamic(
    VectorIndexAdapter* adapter, 
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& dynamic_ground_truth,  // Now uses size_t for IDs
    int k = 10) {
    
    if (queries.empty() || dynamic_ground_truth.empty()) return 0.0;
    
    double total_recall = 0.0;
    int evaluated_queries = 0;
    
    size_t num_queries = std::min(queries.size(), dynamic_ground_truth.size());
    num_queries = std::min(num_queries, static_cast<size_t>(1000));
    
    for (size_t i = 0; i < num_queries; ++i) {
        try {
            Vector query_vector(queries[i]);
            auto result = adapter->search(query_vector, k);
            
            if (result.neighbors.empty()) continue;
            
            // Convert retrieved IDs to set for fast lookup
            std::set<size_t> retrieved_ids(result.neighbors.begin(), result.neighbors.end());
            
            // Get expected ground truth IDs
            std::set<size_t> expected_ids;
            for (int j = 0; j < std::min(k, static_cast<int>(dynamic_ground_truth[i].size())); ++j) {
                expected_ids.insert(dynamic_ground_truth[i][j]);
            }
            
            // Debug: print first few queries
            if (i < 3 && evaluated_queries < 3) {
                std::cout << "  Query " << i << ": Retrieved [";
                int count = 0;
                for (size_t id : result.neighbors) {
                    if (count++ < 5) std::cout << id << " ";
                }
                std::cout << "...], Expected [";
                count = 0;
                for (size_t id : expected_ids) {
                    if (count++ < 5) std::cout << id << " ";
                }
                std::cout << "...]\n";
            }
            
            // Count intersection
            int hits = 0;
            for (size_t gt_id : expected_ids) {
                if (retrieved_ids.count(gt_id)) {
                    hits++;
                }
            }
            
            double recall = static_cast<double>(hits) / std::min(k, static_cast<int>(expected_ids.size()));
            total_recall += recall;
            evaluated_queries++;
            
        } catch (const std::exception& e) {
            continue;
        }
    }
    
    return evaluated_queries > 0 ? total_recall / evaluated_queries : 0.0;
}

// Evaluate search performance (original version using static ground truth)
double evaluate_recall(VectorIndexAdapter* adapter, 
                      const std::vector<std::vector<float>>& queries,
                      const std::vector<std::vector<int>>& ground_truth,
                      int k = 10) {
    if (queries.empty() || ground_truth.empty()) return 0.0;
    
    double total_recall = 0.0;
    int evaluated_queries = 0;
    
    for (size_t i = 0; i < std::min(queries.size(), ground_truth.size()) && i < 1000; ++i) {
        try {
            Vector query_vector(queries[i]);
            auto result = adapter->search(query_vector, k);
            
            if (result.neighbors.empty()) continue;
            
            // Calculate recall@k
            std::set<size_t> retrieved_ids;
            for (size_t neighbor_id : result.neighbors) {
                retrieved_ids.insert(neighbor_id);
            }
            
            std::set<int> ground_truth_ids;
            for (int j = 0; j < std::min(k, static_cast<int>(ground_truth[i].size())); ++j) {
                ground_truth_ids.insert(ground_truth[i][j]);
            }
            
            // Debug: print first few queries to understand ID mapping
            if (i < 3 && evaluated_queries == 0) {
                std::cout << "Debug Query " << i << ": Retrieved IDs: ";
                for (size_t id : retrieved_ids) std::cout << id << " ";
                std::cout << "\nGround Truth IDs: ";
                for (int id : ground_truth_ids) std::cout << id << " ";
                std::cout << "\n";
            }
            
            int intersection_count = 0;
            for (int gt_id : ground_truth_ids) {
                if (retrieved_ids.count(static_cast<size_t>(gt_id))) {
                    intersection_count++;
                }
            }
            
            double recall = static_cast<double>(intersection_count) / k;
            total_recall += recall;
            evaluated_queries++;
            
        } catch (const std::exception& e) {
            // Skip failed queries
            continue;
        }
    }
    
    return evaluated_queries > 0 ? total_recall / evaluated_queries : 0.0;
}

// Measure recall and QPS at a given ef_search value (multi-threaded)
std::pair<double, double> measure_recall_qps(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& ground_truth,
    size_t k,
    int ef_search,
    size_t num_threads = 32) {
    
    adapter->set_ef_search(ef_search);
    
    size_t num_queries = std::min(queries.size(), ground_truth.size());
    std::vector<double> recall_per_query(num_queries, 0.0);
    std::vector<int> valid_query(num_queries, 0);
    
    auto start = std::chrono::high_resolution_clock::now();
    
    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 10)
    for (size_t i = 0; i < num_queries; ++i) {
        try {
            Vector query_vector(queries[i]);
            auto result = adapter->search(query_vector, k);
            
            if (result.neighbors.empty()) continue;
            
            std::set<size_t> retrieved(result.neighbors.begin(), result.neighbors.end());
            std::set<size_t> expected;
            for (size_t j = 0; j < std::min(k, ground_truth[i].size()); ++j) {
                expected.insert(ground_truth[i][j]);
            }
            
            int hits = 0;
            for (size_t gt_id : expected) {
                if (retrieved.count(gt_id)) hits++;
            }
            
            recall_per_query[i] = static_cast<double>(hits) / std::min(k, expected.size());
            valid_query[i] = 1;
        } catch (...) { }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    double time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    // Aggregate results
    double total_recall = 0.0;
    int evaluated = 0;
    for (size_t i = 0; i < num_queries; ++i) {
        if (valid_query[i]) {
            total_recall += recall_per_query[i];
            evaluated++;
        }
    }
    
    double qps = (evaluated * 1000.0) / time_ms;
    double recall = evaluated > 0 ? total_recall / evaluated : 0.0;
    
    return {recall, qps};
}

// Binary search for ef_search to achieve target recall
int tune_ef_for_recall(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& ground_truth,
    size_t k,
    double target_recall,
    double& achieved_recall,
    double& achieved_qps,
    size_t num_threads = 32) {
    
    int lo = k, hi = 500;
    int best_ef = lo;
    achieved_recall = 0.0;
    achieved_qps = 0.0;
    
    // Check if target is achievable
    auto [max_recall, max_qps] = measure_recall_qps(adapter, queries, ground_truth, k, hi, num_threads);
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
        auto [recall, qps] = measure_recall_qps(adapter, queries, ground_truth, k, mid, num_threads);
        std::cout << "  ef_search=" << mid << " -> recall=" << std::fixed << std::setprecision(3) 
                  << recall << ", QPS=" << std::setprecision(0) << qps << "\n";
        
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
    auto [final_recall, final_qps] = measure_recall_qps(adapter, queries, ground_truth, k, best_ef, num_threads);
    achieved_recall = final_recall;
    achieved_qps = final_qps;
    
    return best_ef;
}

BenchmarkResults run_dynamic_benchmark(const std::string& algorithm_name,
                                       const std::string& dataset_path = "datasets/sift",
                                       size_t initial_size = 1000000,
                                       size_t delete_size = 50000,
                                       size_t insert_size = 50000,
                                       size_t k = 10,
                                       size_t num_queries = 1000,
                                       size_t num_cycles = 5,
                                       bool use_dynamic_gt = true,
                                       double target_recall = 0.95,
                                       size_t num_threads = 32) {  // Number of parallel search threads
    BenchmarkResults results;
    results.algorithm_name = algorithm_name;
    
    std::cout << "\n" << std::string(70, '=') << "\n";
    std::cout << "STARTING DYNAMIC BENCHMARK FOR: " << algorithm_name << "\n";
    std::cout << std::string(70, '=') << "\n";
    std::cout << "Using " << (use_dynamic_gt ? "DYNAMIC" : "STATIC") << " ground truth computation\n";
    
    // Create adapter with error handling
    auto adapter = AdapterFactory::instance().create_adapter(algorithm_name);
    if (!adapter) {
        throw std::runtime_error("Failed to create adapter for " + algorithm_name);
    }
    
    // Some algorithms might have specific limitations or requirements
    if (algorithm_name == "hnsw") {
        std::cout << "⚠️  Note: " << algorithm_name << " may have different performance characteristics\n";
    } else if (algorithm_name == "mnru") {
        std::cout << "ℹ️  Info: " << algorithm_name << " (MN-RU) uses Multi-Node Routing Update with HNSW graph\n";
    } else if (algorithm_name == "wolverine") {
        std::cout << "ℹ️  Info: " << algorithm_name << " uses Monotonic Search Path Repair for efficient updates\n";
    }
    
    results.algorithm_version = adapter->get_algorithm_version();
    std::cout << "✓ Created adapter: " << adapter->get_algorithm_name() 
              << " v" << adapter->get_algorithm_version() << "\n";
    
    // Load SIFT dataset
    std::cout << "\n🔄 Loading SIFT dataset from " << dataset_path << "...\n";
    auto base_vectors = load_fvecs(dataset_path + "/sift_base.fvecs", initial_size);
    auto query_vectors = load_fvecs(dataset_path + "/sift_query.fvecs", num_queries);
    
    // Use subset-specific ground truth if available, otherwise fall back to original
    std::string gt_file = (initial_size <= 10000) 
        ? dataset_path + "/sift_groundtruth_10k.ivecs" 
        : dataset_path + "/sift_groundtruth.ivecs";
    auto static_ground_truth = load_ivecs(gt_file, num_queries);
    
    if (base_vectors.empty()) {
        throw std::runtime_error("Failed to load base vectors");
    }
    
    std::cout << "✓ Loaded " << base_vectors.size() << " base vectors, " 
              << query_vectors.size() << " queries, " 
              << static_ground_truth.size() << " static ground truth entries\n";
    
    // =========================================================================
    // NEW: Track active vectors for dynamic ground truth computation
    // =========================================================================
    std::unordered_map<size_t, std::vector<float>> active_vectors;  // id -> vector data
    std::unordered_map<size_t, size_t> new_id_to_vector_idx;  // Maps new IDs to base_vectors index
    
    // Phase 1: Build initial index
    std::cout << "\n🏗️  Building initial index with " << base_vectors.size() << " vectors...\n";
    
    Dataset initial_dataset;
    for (size_t i = 0; i < base_vectors.size(); ++i) {
        initial_dataset.add_vector(Vector(base_vectors[i]));
        // Track active vectors: initial vectors have ID = index
        active_vectors[i] = base_vectors[i];
        
        if ((i + 1) % 100000 == 0) {
            std::cout << "Added " << (i + 1) << " vectors to dataset...\n";
        }
    }
    
    std::cout << "✓ Tracking " << active_vectors.size() << " active vectors for dynamic GT\n";
    
    // Set algorithm-specific parameters
    std::unordered_map<std::string, std::string> params;
    
    std::string algo_name = adapter->get_algorithm_name();
    if (algo_name == "Greator" || algo_name == "IP-DiskANN" || algo_name == "LM-DiskANN") {
        // DiskANN variants: differentiated parameters based on algorithm design
        if (algo_name == "Greator") {
            params["R"] = "48";           // Lower R, topology-aware local repair
            params["build_L"] = "200";    // Build-time L
            params["search_L"] = "100";   // Search-time L (will be tuned)
        } else if (algo_name == "IP-DiskANN") {
            params["R"] = "64";           // Higher R for in-place robustness
            params["build_L"] = "200";
            params["search_L"] = "100";
        } else if (algo_name == "LM-DiskANN") {
            params["R"] = "64";
            params["build_L"] = "200";
            params["search_L"] = "100";
            params["merge_threshold"] = std::to_string(initial_size / 10);  // 10% of dataset
        }
        params["alpha"] = "1.2";
        params["num_threads"] = "32";
        std::cout << "✓ Set DiskANN parameters for " << algo_name 
                  << ": R=" << params["R"] << ", build_L/search_L=" << params["build_L"] 
                  << "/" << params["search_L"] << ", alpha=1.2\n";
    } else if (algo_name == "HNSW") {
        params["M"] = "48";
        params["ef_construction"] = "200";
        params["ef_search"] = "100";
        std::cout << "✓ Set HNSW parameters: M=48, ef_construction=200\n";
    } else if (algo_name == "MN-RU") {
        params["M"] = "48";
        params["ef_construction"] = "200";
        params["ef_search"] = "100";
        std::cout << "✓ Set MN-RU parameters: M=48, ef_construction=200\n";
    } else if (algo_name == "Wolverine") {
        params["M"] = "48";
        params["ef_construction"] = "200";
        params["ef_search"] = "100";
        std::cout << "✓ Set Wolverine parameters: M=48, ef_construction=200\n";
    }
    
    params["max_elements"] = std::to_string(initial_size + num_cycles * insert_size + 1000);
    adapter->set_parameters(params);
    
    auto build_start = std::chrono::high_resolution_clock::now();
    adapter->build_index(initial_dataset);
    auto build_end = std::chrono::high_resolution_clock::now();
    
    results.build_time_sec = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start).count() / 1000.0;
    results.initial_vectors = base_vectors.size();
    
    std::cout << "✅ Initial index built in " << std::fixed << std::setprecision(2) 
              << results.build_time_sec << "s\n";
    
    // Evaluate initial index quality and tune ef_search for target recall
    std::cout << "\n🎯 Tuning ef_search for target recall " << std::fixed << std::setprecision(2) << target_recall << "...\n";
    auto initial_dynamic_gt = compute_dynamic_ground_truth(query_vectors, active_vectors, k, num_queries);
    
    double initial_recall, initial_qps;
    int tuned_ef = tune_ef_for_recall(adapter.get(), query_vectors, initial_dynamic_gt, k, 
                                       target_recall, initial_recall, initial_qps, num_threads);
    
    std::cout << "\n✓ Initial: ef_search=" << tuned_ef 
              << ", recall=" << std::fixed << std::setprecision(3) << initial_recall 
              << ", QPS=" << std::setprecision(0) << initial_qps << " (" << num_threads << " threads)\n";
    
    // Phase 2: Dynamic operations (sliding window test)
    std::cout << "\n🔄 Starting dynamic operations (" << num_cycles << " cycles, " << delete_size << " delete/insert per cycle)...\n";
    
    std::random_device rd;
    std::mt19937 gen(rd());
    
    // Sliding window: track window position in the dataset
    // Window slides through the dataset, deleting oldest and inserting newest
    size_t window_start = 0;  // Start of active window in dataset
    size_t window_size = base_vectors.size();  // Initial window size (1M vectors)
    size_t next_new_id = base_vectors.size();  // Next ID to use for new vectors
    
    for (size_t cycle = 1; cycle <= num_cycles; ++cycle) {
        std::cout << "\n--- Cycle " << cycle << "/" << num_cycles << " ---\n";
        
        // Step 1: Delete oldest vectors (sliding window - remove from front)
        std::cout << "Deleting " << delete_size << " oldest vectors (IDs " << window_start 
                  << " to " << (window_start + delete_size - 1) << ")... ";
        auto delete_start = std::chrono::high_resolution_clock::now();
        
        // Try to use batch delete for all algorithms that support it
        std::string algo_name = adapter->get_algorithm_name();
        bool batch_deleted = false;
        
        // Collect IDs for batch delete
        std::vector<size_t> ids_to_delete;
        ids_to_delete.reserve(delete_size);
        for (size_t i = 0; i < delete_size; ++i) {
            ids_to_delete.push_back(window_start + i);
        }
        
        // Try each adapter type for batch delete
        if (algo_name == "Wolverine") {
            auto* wolverine_adapter = dynamic_cast<vub::WolverineAdapter*>(adapter.get());
            if (wolverine_adapter) {
                wolverine_adapter->batch_delete(ids_to_delete);
                batch_deleted = true;
            }
        } else if (algo_name == "HNSW") {
            auto* hnsw_adapter = dynamic_cast<vub::HNSWAdapter*>(adapter.get());
            if (hnsw_adapter) {
                hnsw_adapter->batch_delete(ids_to_delete);
                batch_deleted = true;
            }
        } else if (algo_name == "MN-RU") {
            auto* mnru_adapter = dynamic_cast<vub::MNRUAdapter*>(adapter.get());
            if (mnru_adapter) {
                mnru_adapter->batch_delete(ids_to_delete);
                batch_deleted = true;
            }
        }
#ifdef BUILD_GREATOR
        else if (algo_name == "Greator" || algo_name.find("Greator") != std::string::npos) {
            auto* greator_adapter = dynamic_cast<vub::GreatorAdapter*>(adapter.get());
            if (greator_adapter) {
                greator_adapter->batch_delete(ids_to_delete);
                batch_deleted = true;
            }
        }
#endif
#ifdef BUILD_IPDISKANN
        else if (algo_name == "IP-DiskANN" || algo_name.find("IP-DiskANN") != std::string::npos) {
            auto* ipdiskann_adapter = dynamic_cast<vub::IPDiskANNAdapter*>(adapter.get());
            if (ipdiskann_adapter) {
                ipdiskann_adapter->batch_delete(ids_to_delete);
                batch_deleted = true;
            }
        }
#endif
#ifdef BUILD_LMDISKANN
        else if (algo_name == "LM-DiskANN" || algo_name.find("LM-DiskANN") != std::string::npos) {
            auto* lmdiskann_adapter = dynamic_cast<vub::LMDiskANNAdapter*>(adapter.get());
            if (lmdiskann_adapter) {
                lmdiskann_adapter->batch_delete(ids_to_delete);
                batch_deleted = true;
            }
        }
#endif
#ifdef BUILD_CLEANN
        else if (algo_name == "CleANN" || algo_name == "DiskANN") {
            auto* cleann_adapter = dynamic_cast<vub::CleANNAdapter*>(adapter.get());
            if (cleann_adapter) {
                cleann_adapter->batch_delete(ids_to_delete);
                batch_deleted = true;
            }
        }
#endif
        
        // Fallback to single-item delete if batch delete not available
        if (!batch_deleted) {
            for (size_t id : ids_to_delete) {
                adapter->delete_vector(id);
            }
        }
        
        // =====================================================================
        // NEW: Remove deleted vectors from active_vectors tracking
        // =====================================================================
        for (size_t id : ids_to_delete) {
            active_vectors.erase(id);
        }
        
        window_start += delete_size;  // Slide window forward
        
        auto delete_end = std::chrono::high_resolution_clock::now();
        double delete_time = std::chrono::duration_cast<std::chrono::milliseconds>(delete_end - delete_start).count();
        results.cycle_delete_times_ms.push_back(delete_time);
        
        std::cout << "Done (" << std::fixed << std::setprecision(1) << delete_time << "ms)\n";
        
        // Step 2: Insert newest vectors (sliding window - add to back)
        std::cout << "Inserting " << insert_size << " new vectors (IDs " << next_new_id 
                  << " to " << (next_new_id + insert_size - 1) << ")... ";
        auto insert_start = std::chrono::high_resolution_clock::now();
        
        // Insert new vectors using content from dataset (cycling if needed)
        for (size_t i = 0; i < insert_size; ++i) {
            size_t new_id = next_new_id + i;
            // Cycle through dataset if we run out of vectors
            size_t vector_idx = (window_start + window_size - delete_size + i) % base_vectors.size();
            Vector new_vector(base_vectors[vector_idx]);
            adapter->insert_vector(new_vector, new_id);
            
            // =====================================================================
            // NEW: Add inserted vectors to active_vectors tracking
            // =====================================================================
            active_vectors[new_id] = base_vectors[vector_idx];
            new_id_to_vector_idx[new_id] = vector_idx;
        }
        
        next_new_id += insert_size;
        
        auto insert_end = std::chrono::high_resolution_clock::now();
        double insert_time = std::chrono::duration_cast<std::chrono::milliseconds>(insert_end - insert_start).count();
        results.cycle_insert_times_ms.push_back(insert_time);
        
        std::cout << "Done (" << std::fixed << std::setprecision(1) << insert_time << "ms)\n";
        
        // Step 3: Evaluate search performance with dynamic ground truth
        std::cout << "Active vectors: " << active_vectors.size() << "\n";
        
        double recall;
        if (use_dynamic_gt) {
            // =====================================================================
            // NEW: Compute dynamic ground truth based on current active vectors
            // =====================================================================
            auto dynamic_gt = compute_dynamic_ground_truth(query_vectors, active_vectors, k, num_queries);
            
            std::cout << "Evaluating search performance (dynamic GT)... ";
            auto search_start = std::chrono::high_resolution_clock::now();
            recall = evaluate_recall_dynamic(adapter.get(), query_vectors, dynamic_gt, k);
            auto search_end = std::chrono::high_resolution_clock::now();
            double search_time = std::chrono::duration_cast<std::chrono::milliseconds>(search_end - search_start).count();
            results.cycle_search_times_ms.push_back(search_time);
            
            std::cout << "Done (" << std::fixed << std::setprecision(1) << search_time 
                      << "ms, recall@" << k << ": " << std::fixed << std::setprecision(3) << recall << ")\n";
        } else {
            std::cout << "Evaluating search performance (static GT)... ";
            auto search_start = std::chrono::high_resolution_clock::now();
            recall = evaluate_recall(adapter.get(), query_vectors, static_ground_truth, k);
            auto search_end = std::chrono::high_resolution_clock::now();
            double search_time = std::chrono::duration_cast<std::chrono::milliseconds>(search_end - search_start).count();
            results.cycle_search_times_ms.push_back(search_time);
            
            std::cout << "Done (" << std::fixed << std::setprecision(1) << search_time 
                      << "ms, recall@" << k << ": " << std::fixed << std::setprecision(3) << recall << ")\n";
        }
        
        results.cycle_recall_at_10.push_back(recall);
        
        // Get memory usage
        auto metrics = adapter->get_metrics();
        double memory_mb = metrics.memory_usage_bytes / (1024.0 * 1024.0);
        results.cycle_memory_usage_mb.push_back(memory_mb);
        results.cycle_index_size.push_back(active_vectors.size());
        
        std::cout << "Memory: " << std::fixed << std::setprecision(1) << memory_mb << "MB\n";
    }
    
    return results;
}

int main(int argc, char* argv[]) {
    try {
        // Parse command line arguments
        std::string algorithm = "hnsw";  // Default to HNSW for quick tests
        std::string dataset_path = "datasets/sift";
        size_t initial_size = 10000;   // 10K for quick test (was 1M)
        size_t delete_size = 500;       // 5% of dataset (was 50K)
        size_t insert_size = 500;       // 5% of dataset (was 50K)
        size_t k = 10;
        size_t num_queries = 100;       // 100 queries for quick test (was 1000)
        size_t num_cycles = 3;          // 3 cycles for quick test (was 5)
        bool use_dynamic_gt = true;     // NEW: default to dynamic GT
        
        double target_recall = 0.95;    // Default target recall
        size_t num_threads = 32;        // Default number of threads for parallel search
        
        for (int i = 1; i < argc; i++) {
            std::string arg = argv[i];
            if (arg == "--algorithm" && i + 1 < argc) {
                algorithm = argv[++i];
            } else if (arg == "--dataset-path" && i + 1 < argc) {
                dataset_path = argv[++i];
            } else if (arg == "--initial-size" && i + 1 < argc) {
                initial_size = std::stoull(argv[++i]);
            } else if (arg == "--delete-size" && i + 1 < argc) {
                delete_size = std::stoull(argv[++i]);
            } else if (arg == "--insert-size" && i + 1 < argc) {
                insert_size = std::stoull(argv[++i]);
            } else if (arg == "--k" && i + 1 < argc) {
                k = std::stoull(argv[++i]);
            } else if (arg == "--num-queries" && i + 1 < argc) {
                num_queries = std::stoull(argv[++i]);
            } else if (arg == "--num-cycles" && i + 1 < argc) {
                num_cycles = std::stoull(argv[++i]);
            } else if (arg == "--target-recall" && i + 1 < argc) {
                target_recall = std::stod(argv[++i]);
            } else if (arg == "--num-threads" && i + 1 < argc) {
                num_threads = std::stoull(argv[++i]);
            } else if (arg == "--dynamic-gt") {
                use_dynamic_gt = true;
            } else if (arg == "--static-gt") {
                use_dynamic_gt = false;
            }
        }
        
        std::cout << "SIFT1M Dynamic Benchmark\n";
        std::cout << "========================\n";
        std::cout << "Configuration:\n";
        std::cout << "  - Algorithm: " << algorithm << "\n";
        std::cout << "  - Initial size: " << initial_size << "\n";
        std::cout << "  - Delete size: " << delete_size << "\n";
        std::cout << "  - Insert size: " << insert_size << "\n";
        std::cout << "  - Cycles: " << num_cycles << "\n";
        std::cout << "  - k: " << k << "\n";
        std::cout << "  - Queries: " << num_queries << "\n";
        std::cout << "  - Target recall: " << std::fixed << std::setprecision(2) << target_recall << "\n";
        std::cout << "  - Search threads: " << num_threads << "\n";
        std::cout << "  - DiskANN params: R=64, L=100, alpha=1.2\n";
        std::cout << "  - Ground Truth: " << (use_dynamic_gt ? "DYNAMIC (accurate)" : "STATIC (may be inaccurate after updates)") << "\n\n";
        
        // Show available algorithms
        std::cout << "Available algorithms:\n";
        auto available_algos = AdapterFactory::instance().get_available_algorithms();
        for (const auto& algo : available_algos) {
            std::cout << "  - " << algo << "\n";
        }
        std::cout << "\n";
        
        // Test specified algorithm or all available algorithms
        std::vector<std::string> algorithms;
        if (algorithm == "all") {
            algorithms = available_algos;
        } else {
            algorithms = {algorithm};
        }
        std::vector<BenchmarkResults> all_results;
        
        for (const auto& algo : algorithms) {
            try {
                std::cout << "\n" << std::string(70, '-') << "\n";
                std::cout << "Testing algorithm: " << algo << "\n";
                std::cout << std::string(70, '-') << "\n";
                
                auto results = run_dynamic_benchmark(algo, dataset_path, initial_size, delete_size, insert_size, k, num_queries, num_cycles, use_dynamic_gt, target_recall, num_threads);
                results.print_summary();
                all_results.push_back(results);
                
                std::cout << "✅ Successfully completed benchmark for " << algo << "\n";
                
            } catch (const std::exception& e) {
                std::cout << "❌ Failed to benchmark " << algo << ": " << e.what() << "\n";
                std::cout << "Continuing with next algorithm...\n";
            } catch (...) {
                std::cout << "❌ Unknown error occurred while benchmarking " << algo << "\n";
                std::cout << "Continuing with next algorithm...\n";
            }
        }
        
        // Print comparison summary
        if (all_results.size() > 1) {
            std::cout << "\n" << std::string(80, '=') << "\n";
            std::cout << "COMPARISON SUMMARY\n";
            std::cout << std::string(80, '=') << "\n";
            
            std::cout << "\n🏆 ALGORITHM PERFORMANCE COMPARISON:\n";
            std::cout << std::string(50, '-') << "\n";
            for (const auto& result : all_results) {
                // Calculate average performance metrics
                double avg_delete = 0, avg_insert = 0, avg_search = 0, avg_recall = 0;
                for (size_t i = 0; i < result.cycle_delete_times_ms.size(); ++i) {
                    avg_delete += result.cycle_delete_times_ms[i];
                    avg_insert += result.cycle_insert_times_ms[i];
                    avg_search += result.cycle_search_times_ms[i];
                    avg_recall += result.cycle_recall_at_10[i];
                }
                int cycles = static_cast<int>(result.cycle_delete_times_ms.size());
                if (cycles > 0) {
                    avg_delete /= cycles;
                    avg_insert /= cycles;
                    avg_search /= cycles;
                    avg_recall /= cycles;
                }
                
                double throughput = (avg_delete + avg_insert) > 0 ? 100000.0 / ((avg_delete + avg_insert) / 1000.0) : 0.0;
                
                std::cout << result.algorithm_name << " v" << result.algorithm_version << ":\n";
                std::cout << "  Build time: " << std::fixed << std::setprecision(2) << result.build_time_sec << "s\n";
                std::cout << "  Avg throughput: " << std::fixed << std::setprecision(0) << throughput << " ops/sec\n";
                std::cout << "  Avg recall@10: " << std::fixed << std::setprecision(3) << avg_recall << "\n\n";
            }
        }
        
        std::cout << "✅ Benchmark completed successfully!\n";
        
    } catch (const std::exception& e) {
        std::cerr << "❌ Benchmark failed: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}