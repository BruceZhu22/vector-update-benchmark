/**
 * Fixed 95% Recall Benchmark
 * 
 * Tests dynamic update performance at a FIXED recall target (95%)
 * Auto-tunes ef_search parameter to maintain target recall
 * Displays index degree statistics after each update cycle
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

struct FixedRecallResults {
    std::string algorithm_name;
    std::string algorithm_version;
    
    double build_time_sec = 0.0;
    size_t initial_vectors = 0;
    size_t dimension = 0;
    
    // Target recall
    double target_recall = 0.95;
    
    // Results per cycle
    std::vector<double> cycle_delete_times_ms;
    std::vector<double> cycle_insert_times_ms;
    std::vector<double> cycle_search_times_ms;
    std::vector<double> cycle_recall;
    std::vector<size_t> cycle_ef_search;
    std::vector<double> cycle_memory_mb;
    std::vector<double> cycle_qps;  // queries per second
    
    // Degree stats per cycle
    std::vector<size_t> cycle_max_degree;
    std::vector<double> cycle_avg_degree;
    std::vector<size_t> cycle_min_degree;
    std::vector<size_t> cycle_count_low_degree;
    
    void print_summary() const {
        std::cout << "\n" << std::string(80, '=') << "\n";
        std::cout << "FIXED RECALL BENCHMARK RESULTS - " << algorithm_name << " v" << algorithm_version;
        std::cout << "\n" << std::string(80, '=') << "\n";
        
        std::cout << "Target Recall: " << std::fixed << std::setprecision(1) << (target_recall * 100) << "%\n";
        std::cout << "Dimensions: " << dimension << "\n";
        std::cout << "Initial vectors: " << initial_vectors << "\n";
        std::cout << "Build time: " << std::fixed << std::setprecision(2) << build_time_sec << "s\n\n";
        
        int cycles = static_cast<int>(cycle_delete_times_ms.size());
        
        std::cout << "Per-Cycle Performance:\n";
        std::cout << "-----------------------------------------------------------------------\n";
        std::cout << "Cycle | Recall | ef_search |    QPS   | Delete(ms) | Insert(ms) | Memory(MB)\n";
        std::cout << "-----------------------------------------------------------------------\n";
        
        for (int i = 0; i < cycles; ++i) {
            std::cout << std::setw(5) << (i + 1) << " | "
                      << std::fixed << std::setprecision(3) << std::setw(6) << cycle_recall[i] << " | "
                      << std::setw(9) << cycle_ef_search[i] << " | "
                      << std::setw(8) << std::setprecision(0) << cycle_qps[i] << " | "
                      << std::setw(10) << std::setprecision(1) << cycle_delete_times_ms[i] << " | "
                      << std::setw(10) << cycle_insert_times_ms[i] << " | "
                      << std::setw(9) << cycle_memory_mb[i] << "\n";
        }
        std::cout << "-----------------------------------------------------------------------\n\n";
        
        std::cout << "Index Degree Statistics:\n";
        std::cout << "-----------------------------------------------------------------------\n";
        std::cout << "Cycle | Max Deg | Avg Deg | Min Deg | Count(deg<2)\n";
        std::cout << "-----------------------------------------------------------------------\n";
        
        for (int i = 0; i < cycles; ++i) {
            std::cout << std::setw(5) << (i + 1) << " | "
                      << std::setw(7) << cycle_max_degree[i] << " | "
                      << std::fixed << std::setprecision(2) << std::setw(7) << cycle_avg_degree[i] << " | "
                      << std::setw(7) << cycle_min_degree[i] << " | "
                      << std::setw(12) << cycle_count_low_degree[i] << "\n";
        }
        std::cout << "-----------------------------------------------------------------------\n";
        
        // Calculate averages
        double avg_recall = 0, avg_qps = 0, avg_memory = 0;
        double avg_max_deg = 0, avg_avg_deg = 0, avg_min_deg = 0, avg_low_count = 0;
        
        for (int i = 0; i < cycles; ++i) {
            avg_recall += cycle_recall[i];
            avg_qps += cycle_qps[i];
            avg_memory += cycle_memory_mb[i];
            avg_max_deg += cycle_max_degree[i];
            avg_avg_deg += cycle_avg_degree[i];
            avg_min_deg += cycle_min_degree[i];
            avg_low_count += cycle_count_low_degree[i];
        }
        
        if (cycles > 0) {
            avg_recall /= cycles;
            avg_qps /= cycles;
            avg_memory /= cycles;
            avg_max_deg /= cycles;
            avg_avg_deg /= cycles;
            avg_min_deg /= cycles;
            avg_low_count /= cycles;
        }
        
        std::cout << "\nAVERAGES:\n";
        std::cout << "  Recall: " << std::fixed << std::setprecision(3) << avg_recall 
                  << " (target: " << target_recall << ")\n";
        std::cout << "  QPS: " << std::setprecision(0) << avg_qps << "\n";
        std::cout << "  Memory: " << std::setprecision(1) << avg_memory << " MB\n";
        std::cout << "  Max Degree: " << std::setprecision(1) << avg_max_deg << "\n";
        std::cout << "  Avg Degree: " << std::setprecision(2) << avg_avg_deg << "\n";
        std::cout << "  Min Degree: " << std::setprecision(1) << avg_min_deg << "\n";
        std::cout << "  Count(deg<2): " << std::setprecision(0) << avg_low_count << "\n";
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
            std::cout << "Loaded " << count << " vectors (dim=" << dimension << ")...\n";
        }
    }
    
    file.close();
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
    
    size_t num_queries_to_process = std::min(queries.size(), max_queries);
    std::vector<std::vector<size_t>> ground_truth(num_queries_to_process);
    
    #pragma omp parallel for schedule(dynamic, 10)
    for (size_t i = 0; i < num_queries_to_process; ++i) {
        ground_truth[i] = compute_single_query_ground_truth(queries[i], active_vectors, k);
    }
    
    return ground_truth;
}

// Evaluate recall with timing, returns {recall, qps}
std::pair<double, double> evaluate_recall_with_timing(
    VectorIndexAdapter* adapter, 
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& dynamic_ground_truth,
    int k = 10) {
    
    if (queries.empty() || dynamic_ground_truth.empty()) return {0.0, 0.0};
    
    double total_recall = 0.0;
    int evaluated_queries = 0;
    
    size_t num_queries = std::min(queries.size(), dynamic_ground_truth.size());
    
    auto search_start = std::chrono::high_resolution_clock::now();
    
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
    
    auto search_end = std::chrono::high_resolution_clock::now();
    double search_time_sec = std::chrono::duration_cast<std::chrono::microseconds>(search_end - search_start).count() / 1000000.0;
    
    double recall = evaluated_queries > 0 ? total_recall / evaluated_queries : 0.0;
    double qps = search_time_sec > 0 ? num_queries / search_time_sec : 0.0;
    
    return {recall, qps};
}

// Auto-tune ef_search to achieve target recall
size_t tune_ef_search(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<size_t>>& ground_truth,
    double target_recall,
    int k,
    size_t& final_ef,
    double& final_recall,
    double& final_qps) {
    
    std::cout << "Auto-tuning ef_search for " << std::fixed << std::setprecision(1) 
              << (target_recall * 100) << "% recall... ";
    
    // Binary search for ef_search
    size_t min_ef = 10;
    // size_t max_ef = 800;  // Unused - we use predefined ef_values
    size_t best_ef = min_ef;
    double best_recall = 0.0;
    double best_qps = 0.0;
    
    // First, find a rough range
    std::vector<size_t> ef_values = {10, 20, 40, 60, 80, 100, 150, 200, 300, 400, 500, 600, 700, 800};
    
    for (size_t ef : ef_values) {
        adapter->set_ef_search(ef);
        auto [recall, qps] = evaluate_recall_with_timing(adapter, queries, ground_truth, k);
        
        if (recall >= target_recall && (best_recall < target_recall || ef < best_ef)) {
            best_ef = ef;
            best_recall = recall;
            best_qps = qps;
            break;  // Found minimum ef that achieves target recall
        }
        
        if (recall > best_recall) {
            best_recall = recall;
            best_ef = ef;
            best_qps = qps;
        }
    }
    
    // If we found an ef that achieves target, try to find a smaller one
    if (best_recall >= target_recall && best_ef > ef_values[0]) {
        size_t prev_ef = ef_values[0];
        for (size_t ef : ef_values) {
            if (ef >= best_ef) break;
            prev_ef = ef;
        }
        
        // Fine-tune between prev_ef and best_ef
        for (size_t ef = prev_ef; ef <= best_ef; ef += 10) {
            adapter->set_ef_search(ef);
            auto [recall, qps] = evaluate_recall_with_timing(adapter, queries, ground_truth, k);
            
            if (recall >= target_recall) {
                best_ef = ef;
                best_recall = recall;
                best_qps = qps;
                break;
            }
        }
    }
    
    // Set final ef_search
    adapter->set_ef_search(best_ef);
    
    std::cout << "ef_search=" << best_ef << ", recall=" << std::fixed << std::setprecision(3) << best_recall 
              << ", QPS=" << std::setprecision(0) << best_qps << "\n";
    
    final_ef = best_ef;
    final_recall = best_recall;
    final_qps = best_qps;
    
    return best_ef;
}

FixedRecallResults run_fixed_recall_benchmark(
    const std::string& algorithm_name,
    const std::string& dataset_path,
    size_t initial_size,
    size_t delete_size,
    size_t insert_size,
    size_t k,
    size_t num_queries,
    size_t num_cycles,
    double target_recall) {
    
    FixedRecallResults results;
    results.algorithm_name = algorithm_name;
    results.target_recall = target_recall;
    
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "FIXED RECALL BENCHMARK: " << algorithm_name << " @ " 
              << std::fixed << std::setprecision(1) << (target_recall * 100) << "% target recall\n";
    std::cout << std::string(80, '=') << "\n";
    
    auto adapter = AdapterFactory::instance().create_adapter(algorithm_name);
    if (!adapter) {
        throw std::runtime_error("Failed to create adapter for " + algorithm_name);
    }
    
    results.algorithm_version = adapter->get_algorithm_version();
    std::cout << "✓ Adapter: " << adapter->get_algorithm_name() 
              << " v" << adapter->get_algorithm_version() << "\n";
    
    // Determine dataset files based on path
    std::string base_file, query_file;
    if (dataset_path.find("gist") != std::string::npos) {
        base_file = dataset_path + "/gist_base.fvecs";
        query_file = dataset_path + "/gist_query.fvecs";
    } else {
        // Default to SIFT format
        base_file = dataset_path + "/sift_base.fvecs";
        query_file = dataset_path + "/sift_query.fvecs";
    }
    
    std::cout << "\n🔄 Loading dataset...\n";
    auto base_vectors = load_fvecs(base_file, initial_size);
    auto query_vectors = load_fvecs(query_file, num_queries);
    
    if (base_vectors.empty()) {
        throw std::runtime_error("Failed to load base vectors from " + base_file);
    }
    
    results.dimension = base_vectors[0].size();
    std::cout << "✓ Loaded " << base_vectors.size() << " base vectors (" << results.dimension << "-dim), " 
              << query_vectors.size() << " queries\n";
    
    // Track active vectors
    std::unordered_map<size_t, std::vector<float>> active_vectors;
    
    // Build initial index
    std::cout << "\n🏗️  Building initial index...\n";
    
    Dataset initial_dataset;
    for (size_t i = 0; i < base_vectors.size(); ++i) {
        initial_dataset.add_vector(Vector(base_vectors[i]));
        active_vectors[i] = base_vectors[i];
    }
    
    auto build_start = std::chrono::high_resolution_clock::now();
    adapter->build_index(initial_dataset);
    auto build_end = std::chrono::high_resolution_clock::now();
    
    results.build_time_sec = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start).count() / 1000.0;
    results.initial_vectors = base_vectors.size();
    
    std::cout << "✅ Index built in " << std::fixed << std::setprecision(2) << results.build_time_sec << "s\n";
    
    // Show initial degree statistics
    auto initial_stats = adapter->get_degree_stats();
    if (initial_stats.total_nodes > 0) {
        std::cout << "Initial degree: max:" << initial_stats.max_degree 
                  << "  avg:" << std::fixed << std::setprecision(2) << initial_stats.avg_degree 
                  << "  min:" << initial_stats.min_degree 
                  << "  count(deg<2):" << initial_stats.count_low_degree << "\n";
    }
    
    // Tune initial ef_search for target recall
    std::cout << "\n🎯 Tuning ef_search for target recall...\n";
    auto initial_gt = compute_dynamic_ground_truth(query_vectors, active_vectors, k, num_queries);
    
    size_t current_ef = 50;
    double current_recall = 0.0;
    double current_qps = 0.0;
    tune_ef_search(adapter.get(), query_vectors, initial_gt, target_recall, k, 
                   current_ef, current_recall, current_qps);
    
    std::cout << "\n🔄 Starting dynamic operations (" << num_cycles << " cycles)...\n";
    
    size_t window_start = 0;
    size_t next_new_id = base_vectors.size();
    
    for (size_t cycle = 1; cycle <= num_cycles; ++cycle) {
        std::cout << "\n--- Cycle " << cycle << "/" << num_cycles << " ---\n";
        
        // Delete
        std::cout << "Deleting " << delete_size << " vectors... " << std::flush;
        std::cout << "(IDs " << window_start << "-" << (window_start + delete_size - 1) << ")... " << std::flush;
        
        auto delete_start = std::chrono::high_resolution_clock::now();
        
        std::vector<size_t> ids_to_delete;
        for (size_t i = 0; i < delete_size; ++i) {
            ids_to_delete.push_back(window_start + i);
        }
        
        std::cout << "prepared list... " << std::flush;
        std::string algo_name = adapter->get_algorithm_name();
        std::cout << "algo=" << algo_name << "... " << std::flush;
        
        bool batch_deleted = false;
        if (algo_name == "Wolverine") {
            std::cout << "calling batch_delete... " << std::flush;
            auto* wolverine_adapter = dynamic_cast<vub::WolverineAdapter*>(adapter.get());
            if (wolverine_adapter) {
                std::cout << "adapter valid... " << std::flush;
                wolverine_adapter->batch_delete(ids_to_delete);
                std::cout << "done... " << std::flush;
                batch_deleted = true;
            }
        } else if (algo_name == "HNSW") {
            auto* hnsw_adapter = dynamic_cast<vub::HNSWAdapter*>(adapter.get());
            if (hnsw_adapter) { hnsw_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        } else if (algo_name == "MN-RU") {
            auto* mnru_adapter = dynamic_cast<vub::MNRUAdapter*>(adapter.get());
            if (mnru_adapter) { mnru_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#ifdef BUILD_GREATOR
        else if (algo_name == "Greator" || algo_name.find("Greator") != std::string::npos) {
            auto* greator_adapter = dynamic_cast<vub::GreatorAdapter*>(adapter.get());
            if (greator_adapter) { greator_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#endif
#ifdef BUILD_IPDISKANN
        else if (algo_name == "IP-DiskANN" || algo_name.find("IP-DiskANN") != std::string::npos) {
            auto* ipdiskann_adapter = dynamic_cast<vub::IPDiskANNAdapter*>(adapter.get());
            if (ipdiskann_adapter) { ipdiskann_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#endif
#ifdef BUILD_LMDISKANN
        else if (algo_name == "LM-DiskANN" || algo_name.find("LM-DiskANN") != std::string::npos) {
            auto* lmdiskann_adapter = dynamic_cast<vub::LMDiskANNAdapter*>(adapter.get());
            if (lmdiskann_adapter) { lmdiskann_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#endif
#ifdef BUILD_CLEANN
        else if (algo_name == "CleANN" || algo_name.find("CleANN") != std::string::npos) {
            // CleANN's batch_delete calls consolidate_deletes internally
            // This also covers "DiskANN (CleANN-based)" alias
            auto* cleann_adapter = dynamic_cast<vub::CleANNAdapter*>(adapter.get());
            if (cleann_adapter) { cleann_adapter->batch_delete(ids_to_delete); batch_deleted = true; }
        }
#endif
            // For other algorithms, use individual delete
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
        std::cout << "Inserting " << insert_size << " vectors... ";
        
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
        
        // Compute new ground truth
        auto dynamic_gt = compute_dynamic_ground_truth(query_vectors, active_vectors, k, num_queries);
        
        // Re-tune ef_search for target recall after update
        tune_ef_search(adapter.get(), query_vectors, dynamic_gt, target_recall, k,
                       current_ef, current_recall, current_qps);
        
        results.cycle_ef_search.push_back(current_ef);
        results.cycle_recall.push_back(current_recall);
        results.cycle_qps.push_back(current_qps);
        results.cycle_search_times_ms.push_back(num_queries * 1000.0 / current_qps);  // Approximate
        
        // Degree statistics
        auto degree_stats = adapter->get_degree_stats();
        results.cycle_max_degree.push_back(degree_stats.max_degree);
        results.cycle_avg_degree.push_back(degree_stats.avg_degree);
        results.cycle_min_degree.push_back(degree_stats.min_degree);
        results.cycle_count_low_degree.push_back(degree_stats.count_low_degree);
        
        std::cout << "Index degree: max:" << degree_stats.max_degree 
                  << "  avg:" << std::fixed << std::setprecision(2) << degree_stats.avg_degree 
                  << "  min:" << degree_stats.min_degree 
                  << "  count(deg<2):" << degree_stats.count_low_degree << "\n";
        
        // Memory
        auto metrics = adapter->get_metrics();
        double memory_mb = metrics.memory_usage_bytes / (1024.0 * 1024.0);
        results.cycle_memory_mb.push_back(memory_mb);
        std::cout << "Memory: " << std::fixed << std::setprecision(1) << memory_mb << "MB\n";
    }
    
    return results;
}

void print_comparison(const std::vector<FixedRecallResults>& all_results, double target_recall) {
    std::cout << "\n" << std::string(120, '=') << "\n";
    std::cout << "FIXED RECALL BENCHMARK COMPARISON @ " << std::fixed << std::setprecision(1) 
              << (target_recall * 100) << "% target\n";
    std::cout << std::string(120, '=') << "\n\n";
    
    // Performance comparison table
    std::cout << "Performance Comparison:\n";
    std::cout << "---------------------------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(15) << "Algorithm"
              << std::right << std::setw(10) << "Build(s)"
              << std::setw(10) << "ef_search"
              << std::setw(10) << "Recall"
              << std::setw(12) << "QPS"
              << std::setw(12) << "Memory(MB)"
              << std::setw(12) << "Throughput" << "\n";
    std::cout << "---------------------------------------------------------------------------------------------------\n";
    
    for (const auto& result : all_results) {
        // Calculate averages
        double avg_ef = 0, avg_recall = 0, avg_qps = 0, avg_memory = 0;
        double avg_delete = 0, avg_insert = 0;
        
        for (size_t i = 0; i < result.cycle_recall.size(); ++i) {
            avg_ef += result.cycle_ef_search[i];
            avg_recall += result.cycle_recall[i];
            avg_qps += result.cycle_qps[i];
            avg_memory += result.cycle_memory_mb[i];
            avg_delete += result.cycle_delete_times_ms[i];
            avg_insert += result.cycle_insert_times_ms[i];
        }
        
        int cycles = static_cast<int>(result.cycle_recall.size());
        if (cycles > 0) {
            avg_ef /= cycles;
            avg_recall /= cycles;
            avg_qps /= cycles;
            avg_memory /= cycles;
            avg_delete /= cycles;
            avg_insert /= cycles;
        }
        
        double throughput = (avg_delete + avg_insert) > 0 ? 
            20000.0 / ((avg_delete + avg_insert) / 1000.0) : 0.0;  // 10K delete + 10K insert
        
        std::cout << std::left << std::setw(15) << result.algorithm_name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << result.build_time_sec
                  << std::setw(10) << std::setprecision(0) << avg_ef
                  << std::setw(10) << std::setprecision(3) << avg_recall
                  << std::setw(12) << std::setprecision(0) << avg_qps
                  << std::setw(12) << std::setprecision(1) << avg_memory
                  << std::setw(12) << std::setprecision(0) << throughput << " ops/s\n";
    }
    std::cout << "---------------------------------------------------------------------------------------------------\n\n";
    
    // Degree comparison table
    std::cout << "Index Degree Comparison (averages across all cycles):\n";
    std::cout << "---------------------------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(15) << "Algorithm"
              << std::right << std::setw(12) << "Max Degree"
              << std::setw(12) << "Avg Degree"
              << std::setw(12) << "Min Degree"
              << std::setw(15) << "Count(deg<2)" << "\n";
    std::cout << "---------------------------------------------------------------------------------------------------\n";
    
    for (const auto& result : all_results) {
        double avg_max = 0, avg_avg = 0, avg_min = 0, avg_low = 0;
        
        for (size_t i = 0; i < result.cycle_max_degree.size(); ++i) {
            avg_max += result.cycle_max_degree[i];
            avg_avg += result.cycle_avg_degree[i];
            avg_min += result.cycle_min_degree[i];
            avg_low += result.cycle_count_low_degree[i];
        }
        
        int cycles = static_cast<int>(result.cycle_max_degree.size());
        if (cycles > 0) {
            avg_max /= cycles;
            avg_avg /= cycles;
            avg_min /= cycles;
            avg_low /= cycles;
        }
        
        std::cout << std::left << std::setw(15) << result.algorithm_name
                  << std::right << std::fixed << std::setprecision(1)
                  << std::setw(12) << avg_max
                  << std::setw(12) << std::setprecision(2) << avg_avg
                  << std::setw(12) << std::setprecision(1) << avg_min
                  << std::setw(15) << std::setprecision(0) << avg_low << "\n";
    }
    std::cout << "---------------------------------------------------------------------------------------------------\n";
}

int main(int argc, char* argv[]) {
    try {
        std::string algorithm = "all";
        std::string dataset_path = "datasets/gist";
        size_t initial_size = 100000;
        size_t delete_size = 10000;
        size_t insert_size = 10000;
        size_t k = 10;
        size_t num_queries = 1000;
        size_t num_cycles = 5;
        double target_recall = 0.95;  // 95% target recall
        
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
            } else if (arg == "--help" || arg == "-h") {
                std::cout << "Fixed Recall Benchmark\n";
                std::cout << "Usage: " << argv[0] << " [options]\n";
                std::cout << "Options:\n";
                std::cout << "  --algorithm <name>      Algorithm to test (default: all)\n";
                std::cout << "  --dataset-path <path>   Path to dataset (default: datasets/gist)\n";
                std::cout << "  --initial-size <n>      Initial index size (default: 100000)\n";
                std::cout << "  --delete-size <n>       Vectors to delete per cycle (default: 10000)\n";
                std::cout << "  --insert-size <n>       Vectors to insert per cycle (default: 10000)\n";
                std::cout << "  --num-cycles <n>        Number of update cycles (default: 5)\n";
                std::cout << "  --num-queries <n>       Number of queries (default: 1000)\n";
                std::cout << "  --k <n>                 k for recall@k (default: 10)\n";
                std::cout << "  --target-recall <r>     Target recall (default: 0.95)\n";
                return 0;
            }
        }
        
        std::cout << "============================================\n";
        std::cout << "Fixed Recall Benchmark (Target: " << std::fixed << std::setprecision(1) 
                  << (target_recall * 100) << "%)\n";
        std::cout << "============================================\n";
        std::cout << "Configuration:\n";
        std::cout << "  Algorithm: " << algorithm << "\n";
        std::cout << "  Dataset path: " << dataset_path << "\n";
        std::cout << "  Initial size: " << initial_size << "\n";
        std::cout << "  Delete/Insert per cycle: " << delete_size << "/" << insert_size << "\n";
        std::cout << "  Number of cycles: " << num_cycles << "\n";
        std::cout << "  Number of queries: " << num_queries << "\n";
        std::cout << "  k: " << k << "\n";
        std::cout << "  Target recall: " << target_recall << "\n";
        std::cout << "============================================\n\n";
        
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
        
        std::vector<FixedRecallResults> all_results;
        
        for (const auto& algo : algorithms) {
            try {
                auto results = run_fixed_recall_benchmark(algo, dataset_path, initial_size, 
                                                          delete_size, insert_size, k, 
                                                          num_queries, num_cycles, target_recall);
                results.print_summary();
                all_results.push_back(results);
                
                std::cout << "✅ Completed: " << algo << "\n";
                
            } catch (const std::exception& e) {
                std::cout << "❌ Failed " << algo << ": " << e.what() << "\n";
            }
        }
        
        if (all_results.size() > 1) {
            print_comparison(all_results, target_recall);
        }
        
        std::cout << "\n✅ Fixed Recall Benchmark completed!\n";
        
    } catch (const std::exception& e) {
        std::cerr << "❌ Benchmark failed: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
