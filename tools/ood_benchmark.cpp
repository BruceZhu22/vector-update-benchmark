/**
 * Text2Image OOD (Out-of-Distribution) Dataset Benchmark
 * 
 * This benchmark tests vector search algorithms on the Yandex Text2Image dataset,
 * which is a canonical OOD dataset where:
 *   - Base vectors: Image embeddings (200-dim, float32)
 *   - Query vectors: Text embeddings (different distribution from images)
 * 
 * This is challenging because queries come from a different distribution than the index.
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

struct OODBenchmarkResults {
    std::string algorithm_name;
    std::string algorithm_version;
    
    // Build metrics
    double build_time_sec = 0.0;
    size_t num_vectors = 0;
    int dimension = 0;
    
    // Search metrics
    double search_time_ms = 0.0;
    double recall_at_1 = 0.0;
    double recall_at_10 = 0.0;
    double recall_at_100 = 0.0;
    double qps = 0.0;
    size_t num_queries = 0;
    
    // Memory
    double memory_usage_mb = 0.0;
    
    void print_summary() const {
        std::cout << "\n" << std::string(60, '=') << "\n";
        std::cout << "OOD BENCHMARK RESULTS - " << algorithm_name;
        if (!algorithm_version.empty()) {
            std::cout << " v" << algorithm_version;
        }
        std::cout << "\n" << std::string(60, '=') << "\n";
        
        std::cout << "Dataset: Text2Image (OOD)\n";
        std::cout << "  - Base vectors: " << num_vectors << " x " << dimension << " (image embeddings)\n";
        std::cout << "  - Queries: " << num_queries << " (text embeddings - different distribution)\n";
        std::cout << "\nBuild Performance:\n";
        std::cout << "  - Build time: " << std::fixed << std::setprecision(2) << build_time_sec << "s\n";
        std::cout << "  - Memory usage: " << std::fixed << std::setprecision(1) << memory_usage_mb << "MB\n";
        
        std::cout << "\nSearch Performance:\n";
        std::cout << "  - Total search time: " << std::fixed << std::setprecision(1) << search_time_ms << "ms\n";
        std::cout << "  - QPS: " << std::fixed << std::setprecision(0) << qps << "\n";
        std::cout << "  - Recall@1: " << std::fixed << std::setprecision(4) << recall_at_1 << "\n";
        std::cout << "  - Recall@10: " << std::fixed << std::setprecision(4) << recall_at_10 << "\n";
        std::cout << "  - Recall@100: " << std::fixed << std::setprecision(4) << recall_at_100 << "\n";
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

// Helper function to read IBIN file (ground truth format)
// Format: [num_queries: uint32][k: uint32][indices: uint32 * num_queries * k]
std::vector<std::vector<int>> load_ibin(const std::string& filename, int max_queries = -1) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    uint32_t num_queries, k;
    file.read(reinterpret_cast<char*>(&num_queries), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&k), sizeof(uint32_t));
    
    std::cout << "Ground truth: " << num_queries << " queries x " << k << " neighbors\n";
    
    if (max_queries > 0 && max_queries < static_cast<int>(num_queries)) {
        num_queries = max_queries;
    }
    
    std::vector<std::vector<int>> ground_truth(num_queries);
    
    for (uint32_t i = 0; i < num_queries; ++i) {
        ground_truth[i].resize(k);
        if (!file.read(reinterpret_cast<char*>(ground_truth[i].data()), k * sizeof(uint32_t))) {
            throw std::runtime_error("Error reading ground truth " + std::to_string(i));
        }
    }
    
    file.close();
    std::cout << "Loaded " << ground_truth.size() << " ground truth entries from " << filename << "\n";
    return ground_truth;
}

// Compute ground truth using brute force (Inner Product for Text2Image)
std::vector<std::vector<int>> compute_ground_truth_ip(
    const std::vector<std::vector<float>>& base,
    const std::vector<std::vector<float>>& queries,
    int k = 100) {
    
    std::cout << "Computing ground truth (inner product) for " << queries.size() 
              << " queries, k=" << k << "...\n";
    
    std::vector<std::vector<int>> ground_truth(queries.size());
    
    #pragma omp parallel for schedule(dynamic, 10)
    for (size_t q = 0; q < queries.size(); ++q) {
        // Priority queue: (negative_ip, index) - we use negative because priority_queue is max-heap
        std::priority_queue<std::pair<float, int>, 
                           std::vector<std::pair<float, int>>,
                           std::greater<std::pair<float, int>>> pq;
        
        for (size_t i = 0; i < base.size(); ++i) {
            // Compute inner product
            float ip = 0.0f;
            for (size_t d = 0; d < queries[q].size(); ++d) {
                ip += queries[q][d] * base[i][d];
            }
            
            if (pq.size() < static_cast<size_t>(k)) {
                pq.push({ip, static_cast<int>(i)});
            } else if (ip > pq.top().first) {
                pq.pop();
                pq.push({ip, static_cast<int>(i)});
            }
        }
        
        // Extract results (in reverse order since we want highest IP first)
        ground_truth[q].resize(k);
        for (int i = k - 1; i >= 0; --i) {
            ground_truth[q][i] = pq.top().second;
            pq.pop();
        }
        
        if ((q + 1) % 100 == 0) {
            std::cout << "\rComputed GT for " << (q + 1) << "/" << queries.size() << " queries" << std::flush;
        }
    }
    std::cout << "\nGround truth computation complete.\n";
    
    return ground_truth;
}

// Evaluate recall at different k values
void evaluate_recall(VectorIndexAdapter* adapter,
                    const std::vector<std::vector<float>>& queries,
                    const std::vector<std::vector<int>>& ground_truth,
                    OODBenchmarkResults& results,
                    int search_k = 100) {
    
    results.num_queries = queries.size();
    
    double total_recall_1 = 0.0;
    double total_recall_10 = 0.0;
    double total_recall_100 = 0.0;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    for (size_t i = 0; i < queries.size(); ++i) {
        Vector query_vector(queries[i]);
        auto result = adapter->search(query_vector, search_k);
        
        if (result.neighbors.empty()) continue;
        
        std::set<size_t> retrieved_ids(result.neighbors.begin(), result.neighbors.end());
        
        // Recall@1
        if (!ground_truth[i].empty() && retrieved_ids.count(ground_truth[i][0])) {
            total_recall_1 += 1.0;
        }
        
        // Recall@10
        int hits_10 = 0;
        for (int j = 0; j < std::min(10, static_cast<int>(ground_truth[i].size())); ++j) {
            if (retrieved_ids.count(ground_truth[i][j])) {
                hits_10++;
            }
        }
        total_recall_10 += static_cast<double>(hits_10) / std::min(10, static_cast<int>(ground_truth[i].size()));
        
        // Recall@100
        int hits_100 = 0;
        for (int j = 0; j < std::min(100, static_cast<int>(ground_truth[i].size())); ++j) {
            if (retrieved_ids.count(ground_truth[i][j])) {
                hits_100++;
            }
        }
        total_recall_100 += static_cast<double>(hits_100) / std::min(100, static_cast<int>(ground_truth[i].size()));
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    results.search_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    results.recall_at_1 = total_recall_1 / queries.size();
    results.recall_at_10 = total_recall_10 / queries.size();
    results.recall_at_100 = total_recall_100 / queries.size();
    results.qps = queries.size() / (results.search_time_ms / 1000.0);
}

void print_usage(const char* program) {
    std::cout << "Usage: " << program << " [options]\n"
              << "Options:\n"
              << "  --algorithm <name>   Algorithm to test (mnru, hnsw, wolverine, diskann, cleann, all)\n"
              << "  --base-file <path>   Path to base vectors file (fbin format)\n"
              << "  --query-file <path>  Path to query vectors file (fbin format)\n"
              << "  --gt-file <path>     Path to ground truth file (ibin format, optional)\n"
              << "  --max-base <n>       Maximum number of base vectors to use (default: all)\n"
              << "  --max-queries <n>    Maximum number of queries to use (default: 1000)\n"
              << "  --ef-construction <n> HNSW ef_construction parameter (default: 200)\n"
              << "  --ef-search <n>      HNSW ef_search parameter (default: 200)\n"
              << "  --M <n>              HNSW M parameter (default: 16)\n"
              << "  --help               Show this help message\n";
}

int main(int argc, char** argv) {
    // Default parameters
    std::string algorithm = "all";
    std::string base_file = "datasets/text2image/base.10M.fbin";
    std::string query_file = "datasets/text2image/query.public.100K.fbin";
    std::string gt_file = "";
    int max_base = -1;
    int max_queries = 1000;  // Default to 1000 queries for faster testing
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
        } else if (arg == "--gt-file" && i + 1 < argc) {
            gt_file = argv[++i];
        } else if (arg == "--max-base" && i + 1 < argc) {
            max_base = std::stoi(argv[++i]);
        } else if (arg == "--max-queries" && i + 1 < argc) {
            max_queries = std::stoi(argv[++i]);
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
    
    std::cout << "============================================\n";
    std::cout << "Text2Image OOD Benchmark\n";
    std::cout << "============================================\n";
    std::cout << "Configuration:\n";
    std::cout << "  Algorithm: " << algorithm << "\n";
    std::cout << "  Base file: " << base_file << "\n";
    std::cout << "  Query file: " << query_file << "\n";
    std::cout << "  Max base vectors: " << (max_base > 0 ? std::to_string(max_base) : "all") << "\n";
    std::cout << "  Max queries: " << max_queries << "\n";
    std::cout << "  HNSW parameters: M=" << M << ", ef_construction=" << ef_construction 
              << ", ef_search=" << ef_search << "\n";
    std::cout << "============================================\n\n";
    
    // Load data
    std::cout << "Loading base vectors...\n";
    std::vector<std::vector<float>> base_vectors;
    try {
        base_vectors = load_fbin(base_file, max_base);
    } catch (const std::exception& e) {
        std::cerr << "Error loading base vectors: " << e.what() << "\n";
        return 1;
    }
    
    std::cout << "\nLoading query vectors...\n";
    std::vector<std::vector<float>> query_vectors;
    try {
        query_vectors = load_fbin(query_file, max_queries);
    } catch (const std::exception& e) {
        std::cerr << "Error loading query vectors: " << e.what() << "\n";
        return 1;
    }
    
    // Load or compute ground truth
    std::vector<std::vector<int>> ground_truth;
    if (!gt_file.empty()) {
        try {
            ground_truth = load_ibin(gt_file, max_queries);
        } catch (const std::exception& e) {
            std::cerr << "Warning: Could not load ground truth: " << e.what() << "\n";
            std::cout << "Will compute ground truth using brute force...\n";
        }
    }
    
    if (ground_truth.empty()) {
        std::cout << "\nComputing ground truth (this may take a while for large datasets)...\n";
        ground_truth = compute_ground_truth_ip(base_vectors, query_vectors, 100);
    }
    
    // Get list of algorithms to test
    std::vector<std::string> algorithms_to_test;
    if (algorithm == "all") {
        algorithms_to_test = {"mnru", "hnsw", "wolverine", "diskann", "cleann"};
    } else {
        algorithms_to_test = {algorithm};
    }
    
    // Test each algorithm
    std::vector<OODBenchmarkResults> all_results;
    
    for (const auto& algo_name : algorithms_to_test) {
        std::cout << "\n" << std::string(60, '-') << "\n";
        std::cout << "Testing algorithm: " << algo_name << "\n";
        std::cout << std::string(60, '-') << "\n";
        
        try {
            auto adapter = AdapterFactory::instance().create_adapter(algo_name);
            if (!adapter) {
                std::cerr << "Failed to create adapter for " << algo_name << "\n";
                continue;
            }
            
            OODBenchmarkResults results;
            results.algorithm_name = algo_name;
            results.algorithm_version = adapter->get_algorithm_version();
            results.num_vectors = base_vectors.size();
            results.dimension = base_vectors[0].size();
            
            // Configure adapter using set_parameters
            std::unordered_map<std::string, std::string> params;
            params["ef_construction"] = std::to_string(ef_construction);
            params["ef_search"] = std::to_string(ef_search);
            params["M"] = std::to_string(M);
            params["max_elements"] = std::to_string(base_vectors.size() + 10000);
            // Use Inner Product (MIPS) for Text2Image OOD dataset
            params["metric"] = "IP";
            adapter->set_parameters(params);
            
            // Build index - convert to Dataset format
            std::cout << "Building index with " << base_vectors.size() << " vectors...\n";
            auto build_start = std::chrono::high_resolution_clock::now();
            
            Dataset dataset;
            for (size_t i = 0; i < base_vectors.size(); ++i) {
                dataset.add_vector(Vector(base_vectors[i]));
            }
            adapter->build_index(dataset);
            
            auto build_end = std::chrono::high_resolution_clock::now();
            results.build_time_sec = std::chrono::duration<double>(build_end - build_start).count();
            
            // Get memory usage
            auto metrics = adapter->get_metrics();
            results.memory_usage_mb = metrics.memory_usage_bytes / (1024.0 * 1024.0);
            
            // Evaluate search performance
            std::cout << "Evaluating search performance...\n";
            evaluate_recall(adapter.get(), query_vectors, ground_truth, results);
            
            results.print_summary();
            all_results.push_back(results);
            
        } catch (const std::exception& e) {
            std::cerr << "Error testing " << algo_name << ": " << e.what() << "\n";
        }
    }
    
    // Print comparison table
    if (all_results.size() > 1) {
        std::cout << "\n" << std::string(100, '=') << "\n";
        std::cout << "OOD BENCHMARK COMPARISON\n";
        std::cout << std::string(100, '=') << "\n";
        std::cout << std::left << std::setw(12) << "Algorithm"
                  << std::right << std::setw(12) << "Build(s)"
                  << std::setw(12) << "Memory(MB)"
                  << std::setw(12) << "QPS"
                  << std::setw(12) << "Recall@1"
                  << std::setw(12) << "Recall@10"
                  << std::setw(12) << "Recall@100"
                  << "\n";
        std::cout << std::string(100, '-') << "\n";
        
        for (const auto& r : all_results) {
            std::cout << std::left << std::setw(12) << r.algorithm_name
                      << std::right << std::setw(12) << std::fixed << std::setprecision(2) << r.build_time_sec
                      << std::setw(12) << std::fixed << std::setprecision(1) << r.memory_usage_mb
                      << std::setw(12) << std::fixed << std::setprecision(0) << r.qps
                      << std::setw(12) << std::fixed << std::setprecision(4) << r.recall_at_1
                      << std::setw(12) << std::fixed << std::setprecision(4) << r.recall_at_10
                      << std::setw(12) << std::fixed << std::setprecision(4) << r.recall_at_100
                      << "\n";
        }
        std::cout << std::string(100, '=') << "\n";
    }
    
    return 0;
}
