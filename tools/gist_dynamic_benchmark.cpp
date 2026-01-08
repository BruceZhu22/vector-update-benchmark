/**
 * GIST Dynamic Benchmark
 * 
 * Tests dynamic update performance on GIST dataset (960-dimensional vectors)
 * Key characteristics:
 * - Very high dimensionality (960 vs SIFT's 128)
 * - Curse of dimensionality effects
 * - L2 (Euclidean) distance
 * - In-distribution (query and base from same distribution)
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
#include <queue>
#include <cmath>

// Include our adapter interfaces
#include "../include/vector_index_adapter.hpp"
#include "../adapters/hnsw/hnsw_adapter.hpp"
#include "../adapters/wolverine/wolverine_adapter.hpp"
#include "../adapters/mnru/mnru_adapter.hpp"

// DiskANN-based adapters are mutually exclusive - include based on build configuration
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

struct BenchmarkResults {
    std::string algorithm_name;
    std::string algorithm_version;
    
    double build_time_sec = 0.0;
    size_t initial_vectors = 0;
    size_t dimension = 0;
    
    std::vector<double> cycle_delete_times_ms;
    std::vector<double> cycle_insert_times_ms;
    std::vector<double> cycle_search_times_ms;
    std::vector<double> cycle_recall_at_10;
    std::vector<double> cycle_memory_usage_mb;
    
    void print_summary() const {
        std::cout << "\n" << std::string(60, '=') << "\n";
        std::cout << "GIST BENCHMARK RESULTS - " << algorithm_name << " v" << algorithm_version;
        std::cout << "\n" << std::string(60, '=') << "\n";
        
        std::cout << "Dataset: GIST (High-dimensional)\n";
        std::cout << "  - Dimensions: " << dimension << "\n";
        std::cout << "  - Initial vectors: " << initial_vectors << "\n";
        std::cout << "  - Build time: " << std::fixed << std::setprecision(2) << build_time_sec << "s\n";
        
        int cycles = static_cast<int>(cycle_delete_times_ms.size());
        std::cout << "\nCycle Performance (" << cycles << " cycles):\n";
        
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
        
        double avg_ops_per_cycle = 100000.0;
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
        
        if (count % 50000 == 0) {
            std::cout << "Loaded " << count << " vectors (dim=" << dimension << ")...\n";
        }
    }
    
    file.close();
    std::cout << "Loaded " << vectors.size() << " vectors from " << filename << "\n";
    return vectors;
}

// Helper function to read IVECS file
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

// Compute ground truth for a single query
std::vector<size_t> compute_single_query_ground_truth(
    const std::vector<float>& query,
    const std::unordered_map<size_t, std::vector<float>>& active_vectors,
    int k = 10) {
    
    if (active_vectors.empty()) return {};
    
    std::priority_queue<std::pair<float, size_t>> max_heap;
    
    for (const auto& [id, vec] : active_vectors) {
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
    
    std::vector<std::pair<float, size_t>> sorted_results;
    while (!max_heap.empty()) {
        sorted_results.push_back(max_heap.top());
        max_heap.pop();
    }
    std::reverse(sorted_results.begin(), sorted_results.end());
    
    std::vector<size_t> result;
    result.reserve(sorted_results.size());
    for (const auto& [dist, id] : sorted_results) {
        result.push_back(id);
    }
    
    return result;
}

// Compute dynamic ground truth for all queries
std::vector<std::vector<size_t>> compute_dynamic_ground_truth(
    const std::vector<std::vector<float>>& queries,
    const std::unordered_map<size_t, std::vector<float>>& active_vectors,
    int k = 10,
    size_t max_queries = 1000) {
    
    std::cout << "Computing dynamic ground truth for " 
              << std::min(queries.size(), max_queries) << " queries, "
              << active_vectors.size() << " active vectors (dim=" 
              << (active_vectors.empty() ? 0 : active_vectors.begin()->second.size()) 
              << "), k=" << k << "... " << std::flush;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    size_t num_queries_to_process = std::min(queries.size(), max_queries);
    std::vector<std::vector<size_t>> ground_truth(num_queries_to_process);
    
    #pragma omp parallel for schedule(dynamic, 10)
    for (size_t i = 0; i < num_queries_to_process; ++i) {
        ground_truth[i] = compute_single_query_ground_truth(queries[i], active_vectors, k);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    
    std::cout << "Done (" << duration_ms << "ms)\n";
    
    return ground_truth;
}

// Evaluate recall using dynamic ground truth
double evaluate_recall_dynamic(
    VectorIndexAdapter* adapter, 
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& dynamic_ground_truth,
    int k = 10) {
    
    if (queries.empty() || dynamic_ground_truth.empty()) return 0.0;
    
    double total_recall = 0.0;
    int evaluated_queries = 0;
    
    size_t num_queries = std::min(queries.size(), dynamic_ground_truth.size());
    
    for (size_t i = 0; i < num_queries; ++i) {
        try {
            Vector query_vector(queries[i]);
            auto result = adapter->search(query_vector, k);
            
            if (result.neighbors.empty()) continue;
            
            std::set<size_t> retrieved_ids(result.neighbors.begin(), result.neighbors.end());
            
            std::set<size_t> expected_ids;
            for (int j = 0; j < std::min(k, static_cast<int>(dynamic_ground_truth[i].size())); ++j) {
                expected_ids.insert(dynamic_ground_truth[i][j]);
            }
            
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

// Measure recall and QPS at a given ef_search value (multi-threaded)
std::pair<double, double> measure_recall_qps(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& ground_truth,
    size_t k,
    int ef_search,
    size_t num_threads = 32) {
    
    // Set ef_search parameter
    std::unordered_map<std::string, std::string> params;
    params["ef_search"] = std::to_string(ef_search);
    params["L_search"] = std::to_string(ef_search);
    adapter->set_parameters(params);
    
    size_t num_queries = std::min(queries.size(), ground_truth.size());
    std::vector<double> recall_per_query(num_queries, 0.0);
    std::vector<int> valid_query(num_queries, 0);
    
    // Multi-threaded search and recall measurement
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

// Tune ef_search to achieve target recall using binary search
int tune_ef_for_recall(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& ground_truth,
    size_t k,
    double target_recall,
    double& achieved_recall,
    double& achieved_qps,
    size_t num_threads = 32) {
    
    int ef_low = 10;
    int ef_high = 500;
    int best_ef = ef_low;
    double best_recall = 0.0;
    double best_qps = 0.0;
    
    // First, check if we can even reach target recall with ef_high
    auto [high_recall, high_qps] = measure_recall_qps(adapter, queries, ground_truth, k, ef_high, num_threads);
    if (high_recall < target_recall) {
        // Can't reach target, use maximum ef
        achieved_recall = high_recall;
        achieved_qps = high_qps;
        return ef_high;
    }
    
    // Binary search for optimal ef_search
    while (ef_low <= ef_high) {
        int ef_mid = (ef_low + ef_high) / 2;
        auto [recall, qps] = measure_recall_qps(adapter, queries, ground_truth, k, ef_mid, num_threads);
        
        if (recall >= target_recall) {
            // This ef works, try to find a smaller one
            best_ef = ef_mid;
            best_recall = recall;
            best_qps = qps;
            ef_high = ef_mid - 1;
        } else {
            // Need higher ef
            ef_low = ef_mid + 1;
        }
    }
    
    // Final verification and fine-tuning
    auto [final_recall, final_qps] = measure_recall_qps(adapter, queries, ground_truth, k, best_ef, num_threads);
    achieved_recall = final_recall;
    achieved_qps = final_qps;
    
    return best_ef;
}

BenchmarkResults run_gist_benchmark(
    const std::string& algorithm_name,
    const std::string& dataset_path,
    size_t initial_size,
    size_t delete_size,
    size_t insert_size,
    size_t k,
    size_t num_queries,
    size_t num_cycles,
    double target_recall = 0.95,
    size_t num_threads = 32) {  // Number of parallel search threads
    
    BenchmarkResults results;
    results.algorithm_name = algorithm_name;
    
    std::cout << "\n" << std::string(70, '=') << "\n";
    std::cout << "STARTING GIST BENCHMARK FOR: " << algorithm_name << "\n";
    std::cout << std::string(70, '=') << "\n";
    
    auto adapter = AdapterFactory::instance().create_adapter(algorithm_name);
    if (!adapter) {
        throw std::runtime_error("Failed to create adapter for " + algorithm_name);
    }
    
    results.algorithm_version = adapter->get_algorithm_version();
    std::cout << "✓ Created adapter: " << adapter->get_algorithm_name() 
              << " v" << adapter->get_algorithm_version() << "\n";
    
    // Load GIST dataset
    std::cout << "\n🔄 Loading GIST dataset (high-dimensional)...\n";
    auto base_vectors = load_fvecs(dataset_path + "/gist_base.fvecs", initial_size);
    auto query_vectors = load_fvecs(dataset_path + "/gist_query.fvecs", num_queries);
    
    if (base_vectors.empty()) {
        throw std::runtime_error("Failed to load base vectors");
    }
    
    results.dimension = base_vectors[0].size();
    std::cout << "✓ Loaded " << base_vectors.size() << " base vectors (" << results.dimension << "-dim), " 
              << query_vectors.size() << " queries\n";
    
    // Track active vectors
    std::unordered_map<size_t, std::vector<float>> active_vectors;
    
    // Build initial index
    std::cout << "\n🏗️  Building initial index with " << base_vectors.size() << " vectors...\n";
    std::cout << "⚠️  Note: GIST is 960-dim (7.5x SIFT), expect longer build times\n";
    
    Dataset initial_dataset;
    for (size_t i = 0; i < base_vectors.size(); ++i) {
        initial_dataset.add_vector(Vector(base_vectors[i]));
        active_vectors[i] = base_vectors[i];
        
        if ((i + 1) % 20000 == 0) {
            std::cout << "Added " << (i + 1) << " vectors to dataset...\n";
        }
    }
    
    // Set DiskANN-specific parameters: R=64, L=100
    std::unordered_map<std::string, std::string> params;
    params["R"] = "64";
    params["L"] = "100";
    params["max_degree"] = "64";
    params["alpha"] = "1.2";
    params["num_threads"] = "32";
    params["max_elements"] = std::to_string(initial_size + num_cycles * insert_size + 100000);
    adapter->set_parameters(params);
    std::cout << "✓ Set parameters: R=64, L=100, alpha=1.2\n";
    
    auto build_start = std::chrono::high_resolution_clock::now();
    adapter->build_index(initial_dataset);
    auto build_end = std::chrono::high_resolution_clock::now();
    
    results.build_time_sec = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start).count() / 1000.0;
    results.initial_vectors = base_vectors.size();
    
    std::cout << "✅ Initial index built in " << std::fixed << std::setprecision(2) 
              << results.build_time_sec << "s\n";
    
    // Show initial degree statistics
    auto initial_degree_stats = adapter->get_degree_stats();
    if (initial_degree_stats.total_nodes > 0) {
        std::cout << "Index degree: max:" << initial_degree_stats.max_degree 
                  << "  avg:" << std::fixed << std::setprecision(2) << initial_degree_stats.avg_degree 
                  << "  min:" << initial_degree_stats.min_degree 
                  << "  count(deg<2):" << initial_degree_stats.count_low_degree << "\n";
    }
    
    // Evaluate initial index quality and tune ef_search for target recall
    std::cout << "\n🎯 Tuning ef_search for target recall " << std::fixed << std::setprecision(2) << target_recall << "...\n";
    auto initial_dynamic_gt = compute_dynamic_ground_truth(query_vectors, active_vectors, k, num_queries);
    
    double initial_recall, initial_qps;
    int tuned_ef = tune_ef_for_recall(adapter.get(), query_vectors, initial_dynamic_gt, k, 
                                       target_recall, initial_recall, initial_qps, num_threads);
    
    std::cout << "\n✓ Initial: ef_search=" << tuned_ef 
              << ", recall=" << std::fixed << std::setprecision(3) << initial_recall 
              << ", QPS=" << std::setprecision(0) << initial_qps << " (" << num_threads << " threads)\n";
    
    // Dynamic operations
    std::cout << "\n🔄 Starting dynamic operations (" << num_cycles << " cycles)...\n";
    
    size_t window_start = 0;
    size_t next_new_id = base_vectors.size();
    
    for (size_t cycle = 1; cycle <= num_cycles; ++cycle) {
        std::cout << "\n--- Cycle " << cycle << "/" << num_cycles << " ---\n";
        
        // Delete
        std::cout << "Deleting " << delete_size << " vectors (IDs " << window_start 
                  << " to " << (window_start + delete_size - 1) << ")... ";
        
        auto delete_start = std::chrono::high_resolution_clock::now();
        
        std::vector<size_t> ids_to_delete;
        for (size_t i = 0; i < delete_size; ++i) {
            ids_to_delete.push_back(window_start + i);
        }
        
        std::string algo_name = adapter->get_algorithm_name();
        bool batch_deleted = false;
        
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
        
        if (!batch_deleted) {
            for (size_t id : ids_to_delete) {
                adapter->delete_vector(id);
            }
        }
        
        for (size_t id : ids_to_delete) {
            active_vectors.erase(id);
        }
        window_start += delete_size;
        
        auto delete_end = std::chrono::high_resolution_clock::now();
        double delete_time = std::chrono::duration_cast<std::chrono::milliseconds>(delete_end - delete_start).count();
        results.cycle_delete_times_ms.push_back(delete_time);
        std::cout << "Done (" << std::fixed << std::setprecision(1) << delete_time << "ms)\n";
        
        // Insert
        std::cout << "Inserting " << insert_size << " vectors (IDs " << next_new_id 
                  << " to " << (next_new_id + insert_size - 1) << ")... ";
        
        auto insert_start = std::chrono::high_resolution_clock::now();
        
        for (size_t i = 0; i < insert_size; ++i) {
            size_t new_id = next_new_id + i;
            size_t vector_idx = (window_start + i) % base_vectors.size();
            Vector new_vector(base_vectors[vector_idx]);
            adapter->insert_vector(new_vector, new_id);
            active_vectors[new_id] = base_vectors[vector_idx];
        }
        next_new_id += insert_size;
        
        auto insert_end = std::chrono::high_resolution_clock::now();
        double insert_time = std::chrono::duration_cast<std::chrono::milliseconds>(insert_end - insert_start).count();
        results.cycle_insert_times_ms.push_back(insert_time);
        std::cout << "Done (" << std::fixed << std::setprecision(1) << insert_time << "ms)\n";
        
        // Evaluate
        std::cout << "Active vectors: " << active_vectors.size() << "\n";
        auto dynamic_gt = compute_dynamic_ground_truth(query_vectors, active_vectors, k, num_queries);
        
        std::cout << "Evaluating search... ";
        auto search_start = std::chrono::high_resolution_clock::now();
        double recall = evaluate_recall_dynamic(adapter.get(), query_vectors, dynamic_gt, k);
        auto search_end = std::chrono::high_resolution_clock::now();
        double search_time = std::chrono::duration_cast<std::chrono::milliseconds>(search_end - search_start).count();
        
        results.cycle_search_times_ms.push_back(search_time);
        results.cycle_recall_at_10.push_back(recall);
        
        std::cout << "Done (" << std::fixed << std::setprecision(1) << search_time 
                  << "ms, recall@" << k << ": " << std::fixed << std::setprecision(3) << recall << ")\n";
        
        // Show degree statistics after update
        auto degree_stats = adapter->get_degree_stats();
        if (degree_stats.total_nodes > 0) {
            std::cout << "Index degree: max:" << degree_stats.max_degree 
                      << "  avg:" << std::fixed << std::setprecision(2) << degree_stats.avg_degree 
                      << "  min:" << degree_stats.min_degree 
                      << "  count(deg<2):" << degree_stats.count_low_degree << "\n";
        }
        
        auto metrics = adapter->get_metrics();
        double memory_mb = metrics.memory_usage_bytes / (1024.0 * 1024.0);
        results.cycle_memory_usage_mb.push_back(memory_mb);
        std::cout << "Memory: " << std::fixed << std::setprecision(1) << memory_mb << "MB\n";
    }
    
    return results;
}

void print_algorithm_info() {
    std::cout << R"(
Algorithm Parameters (same as SIFT benchmark):
----------------------------------------------
HNSW:       M=16, ef_construction=200, ef_search=50
MN-RU:      M=16, ef_construction=200, ef_search=50
Wolverine:  M=16, ef_construction=200, DELETE_MODEL=APPROXIMATE_TWOHOP
CleANN:     R=64, L=100, alpha=1.2

GIST Dataset Characteristics:
-----------------------------
- Dimensions: 960 (7.5x higher than SIFT's 128)
- Distance: L2 (Euclidean)
- Distribution: In-distribution (ID) - query/base from same source
- Challenge: Curse of dimensionality
)" << std::endl;
}

int main(int argc, char* argv[]) {
    try {
        std::string algorithm = "all";
        std::string dataset_path = "datasets/gist";
        size_t initial_size = 100000;  // Default to 100K for faster testing
        size_t delete_size = 10000;
        size_t insert_size = 10000;
        size_t k = 10;
        size_t num_queries = 1000;
        size_t num_cycles = 5;
        double target_recall = 0.95;  // Default target recall
        size_t num_threads = 32;      // Default number of threads for parallel search
        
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
            } else if (arg == "--help" || arg == "-h") {
                std::cout << "GIST Dynamic Benchmark\n";
                std::cout << "Usage: " << argv[0] << " [options]\n";
                std::cout << "Options:\n";
                std::cout << "  --algorithm <name>     Algorithm to test (default: all)\n";
                std::cout << "  --dataset-path <path>  Path to GIST dataset (default: datasets/gist)\n";
                std::cout << "  --initial-size <n>     Initial index size (default: 100000)\n";
                std::cout << "  --delete-size <n>      Vectors to delete per cycle (default: 10000)\n";
                std::cout << "  --insert-size <n>      Vectors to insert per cycle (default: 10000)\n";
                std::cout << "  --num-cycles <n>       Number of update cycles (default: 5)\n";
                std::cout << "  --target-recall <r>    Target recall (default: 0.95)\n";
                std::cout << "  --num-threads <n>      Number of parallel search threads (default: 32)\n";
                std::cout << "  --num-queries <n>      Number of queries (default: 1000)\n";
                std::cout << "  --k <n>                k for recall@k (default: 10)\n";
                return 0;
            }
        }
        
        std::cout << "============================================\n";
        std::cout << "GIST Dynamic Update Benchmark\n";
        std::cout << "============================================\n";
        std::cout << "Configuration:\n";
        std::cout << "  Algorithm: " << algorithm << "\n";
        std::cout << "  Dataset path: " << dataset_path << "\n";
        std::cout << "  Initial size: " << initial_size << "\n";
        std::cout << "  Delete/Insert per cycle: " << delete_size << "/" << insert_size << "\n";
        std::cout << "  Number of cycles: " << num_cycles << "\n";
        std::cout << "  Number of queries: " << num_queries << "\n";
        std::cout << "  k: " << k << "\n";
        std::cout << "  Target recall: " << std::fixed << std::setprecision(2) << target_recall << "\n";
        std::cout << "  Search threads: " << num_threads << "\n";
        std::cout << "  DiskANN params: R=64, L=100, alpha=1.2\n";
        std::cout << "============================================\n";
        
        print_algorithm_info();
        
        std::cout << "Available algorithms:\n";
        auto available_algos = AdapterFactory::instance().get_available_algorithms();
        for (const auto& algo : available_algos) {
            std::cout << "  - " << algo << "\n";
        }
        std::cout << "\n";
        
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
                
                auto results = run_gist_benchmark(algo, dataset_path, initial_size, 
                                                   delete_size, insert_size, k, 
                                                   num_queries, num_cycles, target_recall, num_threads);
                results.print_summary();
                all_results.push_back(results);
                
                std::cout << "✅ Successfully completed benchmark for " << algo << "\n";
                
            } catch (const std::exception& e) {
                std::cout << "❌ Failed to benchmark " << algo << ": " << e.what() << "\n";
            }
        }
        
        // Print comparison
        if (all_results.size() > 1) {
            std::cout << "\n" << std::string(100, '=') << "\n";
            std::cout << "GIST DYNAMIC BENCHMARK COMPARISON\n";
            std::cout << std::string(100, '=') << "\n";
            
            std::cout << std::left << std::setw(15) << "Algorithm"
                      << std::right << std::setw(12) << "Build(s)"
                      << std::setw(12) << "Memory(MB)"
                      << std::setw(18) << "Throughput"
                      << std::setw(15) << "Avg Recall@10" << "\n";
            std::cout << std::string(100, '-') << "\n";
            
            for (const auto& result : all_results) {
                double avg_delete = 0, avg_insert = 0, avg_recall = 0, avg_memory = 0;
                for (size_t i = 0; i < result.cycle_delete_times_ms.size(); ++i) {
                    avg_delete += result.cycle_delete_times_ms[i];
                    avg_insert += result.cycle_insert_times_ms[i];
                    avg_recall += result.cycle_recall_at_10[i];
                    avg_memory += result.cycle_memory_usage_mb[i];
                }
                int cycles = static_cast<int>(result.cycle_delete_times_ms.size());
                if (cycles > 0) {
                    avg_delete /= cycles;
                    avg_insert /= cycles;
                    avg_recall /= cycles;
                    avg_memory /= cycles;
                }
                
                double throughput = (avg_delete + avg_insert) > 0 ? 
                    (delete_size + insert_size) / ((avg_delete + avg_insert) / 1000.0) : 0.0;
                
                std::cout << std::left << std::setw(15) << result.algorithm_name
                          << std::right << std::fixed << std::setprecision(2) 
                          << std::setw(12) << result.build_time_sec
                          << std::setw(12) << std::setprecision(1) << avg_memory
                          << std::setw(12) << std::setprecision(0) << throughput << " ops/s"
                          << std::setw(15) << std::setprecision(3) << avg_recall << "\n";
            }
            std::cout << std::string(100, '=') << "\n";
        }
        
        std::cout << "\n✅ GIST Benchmark completed successfully!\n";
        
    } catch (const std::exception& e) {
        std::cerr << "❌ Benchmark failed: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
