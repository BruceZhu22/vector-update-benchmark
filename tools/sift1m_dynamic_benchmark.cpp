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

// Include our adapter interfaces
#include "../include/vector_index_adapter.hpp"
#include "../adapters/cleann/cleann_adapter.hpp"
// NOTE: DiskANN adapter header not included to avoid symbol conflicts with CleANN
// The "diskann" algorithm name uses CleANN implementation (which is based on DiskANN)
// #include "../adapters/diskann/diskann_adapter.hpp"
#include "../adapters/hnsw/hnsw_adapter.hpp"
#include "../adapters/wolverine/wolverine_adapter.hpp"
#include "../adapters/mnru/mnru_adapter.hpp"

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

// Evaluate search performance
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

BenchmarkResults run_dynamic_benchmark(const std::string& algorithm_name, 
                                       size_t initial_size = 1000000,
                                       size_t delete_size = 50000,
                                       size_t insert_size = 50000,
                                       size_t k = 10,
                                       size_t num_queries = 1000,
                                       size_t num_cycles = 5) {
    BenchmarkResults results;
    results.algorithm_name = algorithm_name;
    
    std::cout << "\n" << std::string(70, '=') << "\n";
    std::cout << "STARTING DYNAMIC BENCHMARK FOR: " << algorithm_name << "\n";
    std::cout << std::string(70, '=') << "\n";
    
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
    std::cout << "\n🔄 Loading SIFT dataset...\n";
    auto base_vectors = load_fvecs("datasets/sift/sift_base.fvecs", initial_size);
    auto query_vectors = load_fvecs("datasets/sift/sift_query.fvecs", num_queries);
    
    // Use subset-specific ground truth if available, otherwise fall back to original
    std::string gt_file = (initial_size <= 10000) 
        ? "datasets/sift/sift_groundtruth_10k.ivecs" 
        : "datasets/sift/sift_groundtruth.ivecs";
    auto ground_truth = load_ivecs(gt_file, num_queries);
    
    if (base_vectors.empty()) {
        throw std::runtime_error("Failed to load base vectors");
    }
    
    std::cout << "✓ Loaded " << base_vectors.size() << " base vectors, " 
              << query_vectors.size() << " queries, " 
              << ground_truth.size() << " ground truth entries\n";
    
    // Phase 1: Build initial index
    std::cout << "\n🏗️  Building initial index with " << base_vectors.size() << " vectors...\n";
    
    Dataset initial_dataset;
    for (size_t i = 0; i < base_vectors.size(); ++i) {
        initial_dataset.add_vector(Vector(base_vectors[i]));
        
        if ((i + 1) % 100000 == 0) {
            std::cout << "Added " << (i + 1) << " vectors to dataset...\n";
        }
    }
    
    auto build_start = std::chrono::high_resolution_clock::now();
    adapter->build_index(initial_dataset);
    auto build_end = std::chrono::high_resolution_clock::now();
    
    results.build_time_sec = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start).count() / 1000.0;
    results.initial_vectors = base_vectors.size();
    
    std::cout << "✅ Initial index built in " << std::fixed << std::setprecision(2) 
              << results.build_time_sec << "s\n";
    
    // Evaluate initial index quality (before any deletions/insertions)
    std::cout << "\n🔍 Evaluating initial index quality...\n";
    double initial_recall = evaluate_recall(adapter.get(), query_vectors, ground_truth, k);
    std::cout << "✓ Initial Recall@" << k << ": " << std::fixed << std::setprecision(3) << initial_recall << "\n";
    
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
        } else if (algo_name == "CleANN" || algo_name == "DiskANN") {
            auto* cleann_adapter = dynamic_cast<vub::CleANNAdapter*>(adapter.get());
            if (cleann_adapter) {
                cleann_adapter->batch_delete(ids_to_delete);
                batch_deleted = true;
            }
        } else if (algo_name == "MN-RU") {
            auto* mnru_adapter = dynamic_cast<vub::MNRUAdapter*>(adapter.get());
            if (mnru_adapter) {
                mnru_adapter->batch_delete(ids_to_delete);
                batch_deleted = true;
            }
        }
        
        // Fallback to single-item delete if batch delete not available
        if (!batch_deleted) {
            for (size_t id : ids_to_delete) {
                adapter->delete_vector(id);
            }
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
        }
        
        next_new_id += insert_size;
        
        auto insert_end = std::chrono::high_resolution_clock::now();
        double insert_time = std::chrono::duration_cast<std::chrono::milliseconds>(insert_end - insert_start).count();
        results.cycle_insert_times_ms.push_back(insert_time);
        
        std::cout << "Done (" << std::fixed << std::setprecision(1) << insert_time << "ms)\n";
        
        // Step 3: Evaluate search performance
        std::cout << "Evaluating search performance... ";
        auto search_start = std::chrono::high_resolution_clock::now();
        
        double recall = evaluate_recall(adapter.get(), query_vectors, ground_truth, 10);
        
        auto search_end = std::chrono::high_resolution_clock::now();
        double search_time = std::chrono::duration_cast<std::chrono::milliseconds>(search_end - search_start).count();
        results.cycle_search_times_ms.push_back(search_time);
        results.cycle_recall_at_10.push_back(recall);
        
        std::cout << "Done (" << std::fixed << std::setprecision(1) << search_time 
                  << "ms, recall@10: " << std::fixed << std::setprecision(3) << recall << ")\n";
        
        // Get memory usage
        auto metrics = adapter->get_metrics();
        double memory_mb = metrics.memory_usage_bytes / (1024.0 * 1024.0);
        results.cycle_memory_usage_mb.push_back(memory_mb);
        results.cycle_index_size.push_back(window_size);  // Window size stays constant
        
        std::cout << "Active vectors: " << window_size << ", Memory: " 
                  << std::fixed << std::setprecision(1) << memory_mb << "MB\n";
    }
    
    return results;
}

int main(int argc, char* argv[]) {
    try {
        // Parse command line arguments
        std::string algorithm = "cleann";  // Default
        std::string dataset_path = "datasets/sift";
        size_t initial_size = 1000000;
        size_t delete_size = 50000;
        size_t insert_size = 50000;
        size_t k = 10;
        size_t num_queries = 1000;
        size_t num_cycles = 5;
        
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
        std::cout << "  - Queries: " << num_queries << "\n\n";
        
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
                
                auto results = run_dynamic_benchmark(algo, initial_size, delete_size, insert_size, k, num_queries, num_cycles);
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