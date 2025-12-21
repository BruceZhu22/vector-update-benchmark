/**
 * Text2Image OOD (Out-of-Distribution) Dynamic Update Benchmark
 * 
 * This benchmark tests vector search algorithms on the Yandex Text2Image dataset
 * with sliding window updates (delete old vectors, insert new vectors).
 * 
 * Key features:
 * - OOD dataset: queries from different distribution than base vectors
 * - Dynamic ground truth computation after each update cycle
 * - Sliding window: continuously delete/insert vectors
 * 
 * Dataset: Yandex Text2Image
 *   - Base vectors: Image embeddings (200-dim, float32)
 *   - Query vectors: Text embeddings (different distribution from images)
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
#include <cmath>
#include <queue>
#include <unordered_set>
#include <unordered_map>

// Include our adapter interfaces
#include "../include/vector_index_adapter.hpp"
// Conditionally include CleANN if available
#ifdef BUILD_CLEANN
#include "../adapters/cleann/cleann_adapter.hpp"
#endif
#include "../adapters/hnsw/hnsw_adapter.hpp"
#include "../adapters/wolverine/wolverine_adapter.hpp"
#include "../adapters/mnru/mnru_adapter.hpp"

using namespace vub;

struct DynamicOODBenchmarkResults {
    std::string algorithm_name;
    std::string algorithm_version;
    
    // Initial build metrics
    double build_time_sec = 0.0;
    size_t initial_vectors = 0;
    int dimension = 0;
    
    // Cycle metrics  
    std::vector<double> cycle_delete_times_ms;
    std::vector<double> cycle_insert_times_ms;
    std::vector<double> cycle_search_times_ms;
    std::vector<double> cycle_recall_at_10;
    std::vector<double> cycle_memory_usage_mb;
    std::vector<size_t> cycle_index_size;
    
    void print_summary() const {
        std::cout << "\n" << std::string(60, '=') << "\n";
        std::cout << "OOD DYNAMIC BENCHMARK RESULTS - " << algorithm_name;
        if (!algorithm_version.empty()) {
            std::cout << " v" << algorithm_version;
        }
        std::cout << "\n" << std::string(60, '=') << "\n";
        
        std::cout << "Dataset: Text2Image (OOD - Out of Distribution)\n";
        std::cout << "  - Initial vectors: " << initial_vectors << " x " << dimension << "\n";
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

// Helper function to read FBIN file (competition format)
// Format: [num_vectors: uint32][dimension: uint32][data: float32 * num_vectors * dimension]
std::vector<std::vector<float>> load_fbin(const std::string& filename, int max_vectors = -1) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    uint32_t num_vectors, dimension;
    file.read(reinterpret_cast<char*>(&num_vectors), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&dimension), sizeof(uint32_t));
    
    std::cout << "File header: " << num_vectors << " vectors x " << dimension << " dimensions\n";
    
    if (max_vectors > 0 && max_vectors < static_cast<int>(num_vectors)) {
        num_vectors = max_vectors;
    }
    
    std::vector<std::vector<float>> vectors(num_vectors);
    
    for (uint32_t i = 0; i < num_vectors; ++i) {
        vectors[i].resize(dimension);
        if (!file.read(reinterpret_cast<char*>(vectors[i].data()), dimension * sizeof(float))) {
            throw std::runtime_error("Error reading vector " + std::to_string(i));
        }
        
        if ((i + 1) % 1000000 == 0) {
            std::cout << "Loaded " << (i + 1) << " vectors...\n";
        }
    }
    
    file.close();
    std::cout << "Loaded " << vectors.size() << " vectors from " << filename << "\n";
    return vectors;
}

// Compute dynamic ground truth using Inner Product (Text2Image uses MIPS)
// Only considers currently active vectors
std::vector<std::vector<int>> compute_dynamic_ground_truth_ip(
    const std::vector<std::vector<float>>& all_vectors,
    const std::unordered_map<size_t, size_t>& active_vectors,  // id -> index mapping
    const std::vector<std::vector<float>>& queries,
    int k = 10) {
    
    std::vector<std::vector<int>> ground_truth(queries.size());
    
    // Build active vector list for efficient iteration
    std::vector<std::pair<size_t, size_t>> active_list;  // (id, index)
    for (const auto& p : active_vectors) {
        active_list.push_back(p);
    }
    
    #pragma omp parallel for schedule(dynamic, 10)
    for (size_t q = 0; q < queries.size(); ++q) {
        // Priority queue: (inner_product, id) - min-heap to keep top-k
        std::priority_queue<std::pair<float, int>, 
                           std::vector<std::pair<float, int>>,
                           std::greater<std::pair<float, int>>> pq;
        
        for (const auto& [id, idx] : active_list) {
            // Compute inner product (for MIPS)
            float ip = 0.0f;
            for (size_t d = 0; d < queries[q].size(); ++d) {
                ip += queries[q][d] * all_vectors[idx][d];
            }
            
            if (pq.size() < static_cast<size_t>(k)) {
                pq.push({ip, static_cast<int>(id)});
            } else if (ip > pq.top().first) {
                pq.pop();
                pq.push({ip, static_cast<int>(id)});
            }
        }
        
        // Extract results (highest IP first)
        ground_truth[q].resize(std::min(static_cast<size_t>(k), pq.size()));
        for (int i = static_cast<int>(ground_truth[q].size()) - 1; i >= 0; --i) {
            ground_truth[q][i] = pq.top().second;
            pq.pop();
        }
    }
    
    return ground_truth;
}

// Evaluate recall using dynamic ground truth
double evaluate_recall_dynamic(
    VectorIndexAdapter* adapter,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<int>>& dynamic_gt,
    int k = 10) {
    
    double total_recall = 0.0;
    
    for (size_t i = 0; i < queries.size(); ++i) {
        Vector query_vector(queries[i]);
        auto result = adapter->search(query_vector, k);
        
        if (result.neighbors.empty() || dynamic_gt[i].empty()) continue;
        
        std::set<size_t> retrieved_ids(result.neighbors.begin(), result.neighbors.end());
        
        int hits = 0;
        int gt_size = std::min(k, static_cast<int>(dynamic_gt[i].size()));
        for (int j = 0; j < gt_size; ++j) {
            if (retrieved_ids.count(dynamic_gt[i][j])) {
                hits++;
            }
        }
        total_recall += static_cast<double>(hits) / gt_size;
    }
    
    return total_recall / queries.size();
}

// Helper function to perform batch delete using adapter-specific methods
void perform_batch_delete(VectorIndexAdapter* adapter, const std::string& algo_name,
                          const std::vector<size_t>& ids_to_delete) {
    bool batch_deleted = false;
    
    // Try adapter-specific batch delete methods
    if (algo_name == "hnsw") {
        auto* hnsw_adapter = dynamic_cast<vub::HNSWAdapter*>(adapter);
        if (hnsw_adapter) {
            hnsw_adapter->batch_delete(ids_to_delete);
            batch_deleted = true;
        }
    } else if (algo_name == "wolverine") {
        auto* wolverine_adapter = dynamic_cast<vub::WolverineAdapter*>(adapter);
        if (wolverine_adapter) {
            wolverine_adapter->batch_delete(ids_to_delete);
            batch_deleted = true;
        }
    } else if (algo_name == "cleann" || algo_name == "diskann") {
        auto* cleann_adapter = dynamic_cast<vub::CleANNAdapter*>(adapter);
        if (cleann_adapter) {
            cleann_adapter->batch_delete(ids_to_delete);
            batch_deleted = true;
        }
    } else if (algo_name == "mnru") {
        auto* mnru_adapter = dynamic_cast<vub::MNRUAdapter*>(adapter);
        if (mnru_adapter) {
            mnru_adapter->batch_delete(ids_to_delete);
            batch_deleted = true;
        }
    }
    
    // Fallback to single-item delete
    if (!batch_deleted) {
        for (size_t id : ids_to_delete) {
            adapter->delete_vector(id);
        }
    }
}

// Helper function to perform batch insert
void perform_batch_insert(VectorIndexAdapter* adapter, 
                          const std::vector<std::pair<size_t, Vector>>& vectors_to_insert) {
    for (const auto& [id, vec] : vectors_to_insert) {
        adapter->insert_vector(vec, id);
    }
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program << " [options]\n"
              << "Options:\n"
              << "  --algorithm <name>     Algorithm to test (mnru, hnsw, wolverine, diskann, cleann, all)\n"
              << "  --base-file <path>     Path to base vectors file (fbin format)\n"
              << "  --query-file <path>    Path to query vectors file (fbin format)\n"
              << "  --initial-size <n>     Initial index size (default: 10000)\n"
              << "  --delete-size <n>      Vectors to delete per cycle (default: 1000)\n"
              << "  --insert-size <n>      Vectors to insert per cycle (default: 1000)\n"
              << "  --num-cycles <n>       Number of update cycles (default: 5)\n"
              << "  --num-queries <n>      Number of queries per evaluation (default: 100)\n"
              << "  --ef-construction <n>  HNSW ef_construction (default: 200)\n"
              << "  --ef-search <n>        HNSW ef_search (default: 200)\n"
              << "  --M <n>                HNSW M (default: 16)\n"
              << "  --help                 Show this help message\n";
}

int main(int argc, char** argv) {
    // Default parameters
    std::string algorithm = "all";
    std::string base_file = "datasets/text2image/base.10M.fbin";
    std::string query_file = "datasets/text2image/query.public.100K.fbin";
    int initial_size = 10000;
    int delete_size = 1000;
    int insert_size = 1000;
    int num_cycles = 5;
    int num_queries = 100;
    int ef_construction = 200;
    int ef_search = 200;
    int M = 16;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--algorithm" && i + 1 < argc) {
            algorithm = argv[++i];
        } else if (arg == "--base-file" && i + 1 < argc) {
            base_file = argv[++i];
        } else if (arg == "--query-file" && i + 1 < argc) {
            query_file = argv[++i];
        } else if (arg == "--initial-size" && i + 1 < argc) {
            initial_size = std::stoi(argv[++i]);
        } else if (arg == "--delete-size" && i + 1 < argc) {
            delete_size = std::stoi(argv[++i]);
        } else if (arg == "--insert-size" && i + 1 < argc) {
            insert_size = std::stoi(argv[++i]);
        } else if (arg == "--num-cycles" && i + 1 < argc) {
            num_cycles = std::stoi(argv[++i]);
        } else if (arg == "--num-queries" && i + 1 < argc) {
            num_queries = std::stoi(argv[++i]);
        } else if (arg == "--ef-construction" && i + 1 < argc) {
            ef_construction = std::stoi(argv[++i]);
        } else if (arg == "--ef-search" && i + 1 < argc) {
            ef_search = std::stoi(argv[++i]);
        } else if (arg == "--M" && i + 1 < argc) {
            M = std::stoi(argv[++i]);
        } else if (arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }
    
    // Calculate required vectors
    int total_vectors_needed = initial_size + num_cycles * insert_size;
    
    std::cout << "============================================\n";
    std::cout << "Text2Image OOD Dynamic Update Benchmark\n";
    std::cout << "============================================\n";
    std::cout << "Configuration:\n";
    std::cout << "  Algorithm: " << algorithm << "\n";
    std::cout << "  Base file: " << base_file << "\n";
    std::cout << "  Query file: " << query_file << "\n";
    std::cout << "  Initial size: " << initial_size << "\n";
    std::cout << "  Delete/Insert per cycle: " << delete_size << "/" << insert_size << "\n";
    std::cout << "  Number of cycles: " << num_cycles << "\n";
    std::cout << "  Number of queries: " << num_queries << "\n";
    std::cout << "  Total vectors needed: " << total_vectors_needed << "\n";
    std::cout << "  HNSW parameters: M=" << M << ", ef_construction=" << ef_construction 
              << ", ef_search=" << ef_search << "\n";
    std::cout << "============================================\n\n";
    
    // Load data
    std::cout << "Loading base vectors...\n";
    std::vector<std::vector<float>> base_vectors;
    try {
        base_vectors = load_fbin(base_file, total_vectors_needed);
    } catch (const std::exception& e) {
        std::cerr << "Error loading base vectors: " << e.what() << "\n";
        return 1;
    }
    
    if (base_vectors.size() < static_cast<size_t>(total_vectors_needed)) {
        std::cerr << "Warning: Not enough vectors in file. Have " << base_vectors.size() 
                  << ", need " << total_vectors_needed << "\n";
        // Adjust cycles
        num_cycles = (base_vectors.size() - initial_size) / insert_size;
        std::cout << "Adjusted to " << num_cycles << " cycles\n";
    }
    
    std::cout << "\nLoading query vectors...\n";
    std::vector<std::vector<float>> query_vectors;
    try {
        query_vectors = load_fbin(query_file, num_queries);
    } catch (const std::exception& e) {
        std::cerr << "Error loading query vectors: " << e.what() << "\n";
        return 1;
    }
    
    int dimension = base_vectors[0].size();
    
    // Get list of algorithms to test
    std::vector<std::string> algorithms_to_test;
    if (algorithm == "all") {
        algorithms_to_test = {"mnru", "hnsw", "wolverine", "diskann", "cleann"};
    } else {
        algorithms_to_test = {algorithm};
    }
    
    // Store all results for comparison
    std::vector<DynamicOODBenchmarkResults> all_results;
    
    // Test each algorithm
    for (const auto& algo_name : algorithms_to_test) {
        std::cout << "\n" << std::string(70, '=') << "\n";
        std::cout << "Testing algorithm: " << algo_name << "\n";
        std::cout << std::string(70, '=') << "\n";
        
        try {
            auto adapter = AdapterFactory::instance().create_adapter(algo_name);
            if (!adapter) {
                std::cerr << "Failed to create adapter for " << algo_name << "\n";
                continue;
            }
            
            DynamicOODBenchmarkResults results;
            results.algorithm_name = algo_name;
            results.algorithm_version = adapter->get_algorithm_version();
            results.initial_vectors = initial_size;
            results.dimension = dimension;
            
            // Configure adapter
            std::unordered_map<std::string, std::string> params;
            params["ef_construction"] = std::to_string(ef_construction);
            params["ef_search"] = std::to_string(ef_search);
            params["M"] = std::to_string(M);
            params["max_elements"] = std::to_string(initial_size + num_cycles * insert_size + 10000);
            // Use Inner Product (MIPS) for Text2Image OOD dataset
            params["metric"] = "IP";
            adapter->set_parameters(params);
            
            // Build initial index
            std::cout << "Building initial index with " << initial_size << " vectors...\n";
            auto build_start = std::chrono::high_resolution_clock::now();
            
            Dataset dataset;
            for (int i = 0; i < initial_size; ++i) {
                dataset.add_vector(Vector(base_vectors[i]));
            }
            adapter->build_index(dataset);
            
            auto build_end = std::chrono::high_resolution_clock::now();
            results.build_time_sec = std::chrono::duration<double>(build_end - build_start).count();
            
            // Track active vectors: map from vector ID to original index in base_vectors
            std::unordered_map<size_t, size_t> active_vectors;
            for (int i = 0; i < initial_size; ++i) {
                active_vectors[i] = i;
            }
            
            // Next ID to use for new vectors
            size_t next_id = initial_size;
            // Pool of vectors to insert (from base_vectors, starting after initial)
            size_t next_insert_idx = initial_size;
            
            // Run update cycles
            std::cout << "\nRunning " << num_cycles << " update cycles...\n";
            
            for (int cycle = 0; cycle < num_cycles; ++cycle) {
                std::cout << "\n--- Cycle " << (cycle + 1) << "/" << num_cycles << " ---\n";
                
                // 1. Delete oldest vectors (FIFO sliding window)
                std::vector<size_t> ids_to_delete;
                auto it = active_vectors.begin();
                for (int d = 0; d < delete_size && it != active_vectors.end(); ++d, ++it) {
                    ids_to_delete.push_back(it->first);
                }
                
                std::cout << "Deleting " << ids_to_delete.size() << " vectors...\n";
                auto delete_start = std::chrono::high_resolution_clock::now();
                perform_batch_delete(adapter.get(), algo_name, ids_to_delete);
                auto delete_end = std::chrono::high_resolution_clock::now();
                double delete_time = std::chrono::duration<double, std::milli>(delete_end - delete_start).count();
                results.cycle_delete_times_ms.push_back(delete_time);
                
                // Remove from active set
                for (auto id : ids_to_delete) {
                    active_vectors.erase(id);
                }
                
                // 2. Insert new vectors
                std::vector<std::pair<size_t, Vector>> vectors_to_insert;
                for (int ins = 0; ins < insert_size && next_insert_idx < base_vectors.size(); ++ins, ++next_insert_idx) {
                    vectors_to_insert.emplace_back(next_id, Vector(base_vectors[next_insert_idx]));
                    active_vectors[next_id] = next_insert_idx;
                    next_id++;
                }
                
                std::cout << "Inserting " << vectors_to_insert.size() << " vectors...\n";
                auto insert_start = std::chrono::high_resolution_clock::now();
                perform_batch_insert(adapter.get(), vectors_to_insert);
                auto insert_end = std::chrono::high_resolution_clock::now();
                double insert_time = std::chrono::duration<double, std::milli>(insert_end - insert_start).count();
                results.cycle_insert_times_ms.push_back(insert_time);
                
                // 3. Compute dynamic ground truth based on current active vectors
                std::cout << "Computing dynamic ground truth for " << active_vectors.size() << " active vectors...\n";
                auto dynamic_gt = compute_dynamic_ground_truth_ip(
                    base_vectors, active_vectors, query_vectors, 10);
                
                // 4. Evaluate recall
                std::cout << "Evaluating search with dynamic ground truth...\n";
                auto search_start = std::chrono::high_resolution_clock::now();
                double recall = evaluate_recall_dynamic(adapter.get(), query_vectors, dynamic_gt, 10);
                auto search_end = std::chrono::high_resolution_clock::now();
                double search_time = std::chrono::duration<double, std::milli>(search_end - search_start).count();
                
                results.cycle_search_times_ms.push_back(search_time);
                results.cycle_recall_at_10.push_back(recall);
                
                // 5. Get memory usage
                auto metrics = adapter->get_metrics();
                results.cycle_memory_usage_mb.push_back(metrics.memory_usage_bytes / (1024.0 * 1024.0));
                results.cycle_index_size.push_back(active_vectors.size());
                
                std::cout << "  Delete: " << std::fixed << std::setprecision(1) << delete_time << "ms, "
                          << "Insert: " << insert_time << "ms, "
                          << "Recall@10: " << std::setprecision(3) << recall << "\n";
            }
            
            results.print_summary();
            all_results.push_back(results);
            
        } catch (const std::exception& e) {
            std::cerr << "Error testing " << algo_name << ": " << e.what() << "\n";
        }
    }
    
    // Print comparison table
    if (all_results.size() > 1) {
        std::cout << "\n" << std::string(100, '=') << "\n";
        std::cout << "OOD DYNAMIC BENCHMARK COMPARISON\n";
        std::cout << std::string(100, '=') << "\n";
        std::cout << std::left << std::setw(12) << "Algorithm"
                  << std::right << std::setw(12) << "Build(s)"
                  << std::setw(15) << "Throughput"
                  << std::setw(15) << "Avg Recall@10"
                  << "\n";
        std::cout << std::string(100, '-') << "\n";
        
        for (const auto& r : all_results) {
            // Calculate average throughput
            double total_ops = 0;
            double total_time_sec = 0;
            for (size_t i = 0; i < r.cycle_delete_times_ms.size(); ++i) {
                total_ops += delete_size + insert_size;
                total_time_sec += (r.cycle_delete_times_ms[i] + r.cycle_insert_times_ms[i]) / 1000.0;
            }
            double throughput = total_time_sec > 0 ? total_ops / total_time_sec : 0;
            
            // Calculate average recall
            double avg_recall = 0;
            for (auto rc : r.cycle_recall_at_10) avg_recall += rc;
            if (!r.cycle_recall_at_10.empty()) avg_recall /= r.cycle_recall_at_10.size();
            
            std::cout << std::left << std::setw(12) << r.algorithm_name
                      << std::right << std::setw(12) << std::fixed << std::setprecision(2) << r.build_time_sec
                      << std::setw(15) << std::fixed << std::setprecision(0) << throughput << " ops/s"
                      << std::setw(15) << std::fixed << std::setprecision(3) << avg_recall
                      << "\n";
        }
        std::cout << std::string(100, '=') << "\n";
    }
    
    return 0;
}
