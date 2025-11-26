#pragma once

#include "vector_index_adapter.hpp"
#include <vector>
#include <string>
#include <memory>
#include <random>
#include <fstream>
#include <chrono>

namespace vub {

/**
 * @brief Workload generation configuration
 */
struct WorkloadConfig {
    size_t num_updates = 1000;
    size_t num_queries = 1000;
    size_t batch_size = 1;
    double insert_ratio = 0.3;   // Ratio of insert operations
    double update_ratio = 0.4;   // Ratio of update operations  
    double delete_ratio = 0.3;   // Ratio of delete operations
    size_t k = 10;              // Number of nearest neighbors to search
    size_t random_seed = 42;
    
    // Advanced settings
    bool interleave_search = true;  // Interleave search with updates
    double search_ratio = 0.1;      // Ratio of operations that are searches
    size_t warmup_queries = 100;    // Number of warmup queries
};

/**
 * @brief Benchmark configuration
 */
struct BenchmarkConfig {
    std::string dataset_path;
    std::string output_dir = "results/raw_data";
    std::vector<std::string> algorithms;
    std::vector<WorkloadConfig> workloads;
    size_t num_runs = 3;           // Number of repetitions for statistical significance
    bool measure_recall = true;
    std::string ground_truth_path; // Optional ground truth for recall measurement
};

/**
 * @brief Performance measurement results
 */
struct BenchmarkResult {
    std::string algorithm_name;
    std::string workload_name;
    UpdateMetrics metrics;
    double recall_at_k = 0.0;
    std::vector<double> per_operation_times; // Time for each operation
    std::chrono::system_clock::time_point timestamp;
    
    // Statistical measures
    double mean_latency() const;
    double median_latency() const;
    double p99_latency() const;
    double std_dev_latency() const;
};

/**
 * @brief Workload generator for creating update/query sequences
 */
class WorkloadGenerator {
public:
    WorkloadGenerator(const Dataset& dataset, const WorkloadConfig& config);
    
    std::vector<UpdateOperation> generate_updates();
    std::vector<Vector> generate_queries();
    std::vector<size_t> generate_ground_truth_ids(); // For updates
    
private:
    const Dataset& dataset_;
    WorkloadConfig config_;
    std::mt19937 rng_;
    std::uniform_int_distribution<size_t> id_dist_;
    std::uniform_real_distribution<double> ratio_dist_;
    
    Vector generate_random_vector();
    size_t get_random_vector_id();
};

/**
 * @brief Main benchmark runner class
 */
class BenchmarkRunner {
public:
    BenchmarkRunner(const BenchmarkConfig& config);
    
    void run_all_benchmarks();
    void run_single_benchmark(const std::string& algorithm_name, 
                             const WorkloadConfig& workload);
    
    void save_results(const std::string& filename) const;
    void generate_report() const;
    
    const std::vector<BenchmarkResult>& get_results() const { return results_; }
    
private:
    BenchmarkConfig config_;
    Dataset dataset_;
    std::vector<BenchmarkResult> results_;
    
    void load_dataset();
    double measure_recall(VectorIndexAdapter& adapter,
                         const std::vector<Vector>& queries,
                         size_t k);
    
    BenchmarkResult run_workload(VectorIndexAdapter& adapter,
                                const WorkloadConfig& workload,
                                const std::string& workload_name);
};

/**
 * @brief Performance analyzer for generating insights from results
 */
class PerformanceAnalyzer {
public:
    PerformanceAnalyzer(const std::vector<BenchmarkResult>& results);
    
    void generate_summary_report(const std::string& output_file) const;
    void generate_detailed_report(const std::string& output_file) const;
    void export_csv(const std::string& output_file) const;
    
    // Analysis methods
    std::string get_best_algorithm_for_latency() const;
    std::string get_best_algorithm_for_throughput() const;
    std::string get_best_algorithm_for_recall() const;
    
    struct AlgorithmComparison {
        std::string algorithm1, algorithm2;
        double latency_improvement;
        double throughput_improvement;
        double recall_difference;
    };
    
    std::vector<AlgorithmComparison> compare_algorithms() const;
    
private:
    std::vector<BenchmarkResult> results_;
    
    void write_csv_header(std::ofstream& file) const;
    void write_csv_row(std::ofstream& file, const BenchmarkResult& result) const;
};

/**
 * @brief Utility functions for I/O and data processing
 */
namespace utils {

/**
 * @brief Load dataset from various formats (fvecs, bin, etc.)
 */
Dataset load_dataset(const std::string& filename);

/**
 * @brief Save dataset to binary format
 */  
void save_dataset(const Dataset& dataset, const std::string& filename);

/**
 * @brief Load ground truth neighbors from file
 */
std::vector<std::vector<size_t>> load_ground_truth(const std::string& filename);

/**
 * @brief Calculate recall@k
 */
double calculate_recall(const std::vector<size_t>& predicted,
                       const std::vector<size_t>& ground_truth,
                       size_t k);

/**
 * @brief Get current memory usage in bytes
 */
size_t get_memory_usage();

/**
 * @brief Get file size in bytes
 */
size_t get_file_size(const std::string& filename);

/**
 * @brief Create directory if it doesn't exist
 */
void create_directory(const std::string& path);

/**
 * @brief Get current timestamp as string
 */
std::string get_timestamp();

/**
 * @brief Generate synthetic dataset
 */
Dataset generate_synthetic_dataset(size_t num_vectors, size_t dimension, 
                                 const std::string& distribution, 
                                 uint32_t seed = 42);

// Helper functions for different file formats
void load_fvecs_dataset(const std::string& filename, Dataset& dataset);
void load_bvecs_dataset(const std::string& filename, Dataset& dataset);
void load_binary_dataset(const std::string& filename, Dataset& dataset);
void load_text_dataset(const std::string& filename, Dataset& dataset);

void save_binary_dataset(const Dataset& dataset, const std::string& filename);
void save_text_dataset(const Dataset& dataset, const std::string& filename);

void load_ivecs_ground_truth(const std::string& filename, std::vector<std::vector<size_t>>& ground_truth);
void load_text_ground_truth(const std::string& filename, std::vector<std::vector<size_t>>& ground_truth);

} // namespace utils

} // namespace vub