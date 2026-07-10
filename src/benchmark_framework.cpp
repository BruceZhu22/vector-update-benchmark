#include "benchmark_framework.hpp"
#include "config_manager.hpp"
#include "vector_index_adapter.hpp"
#include <algorithm>
#include <numeric>
#include <random>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>

namespace vub {

// BenchmarkResult implementation
double BenchmarkResult::mean_latency() const {
    if (per_operation_times.empty()) return 0.0;
    return std::accumulate(per_operation_times.begin(), per_operation_times.end(), 0.0) 
           / per_operation_times.size();
}

double BenchmarkResult::median_latency() const {
    if (per_operation_times.empty()) return 0.0;
    
    std::vector<double> sorted_times = per_operation_times;
    std::sort(sorted_times.begin(), sorted_times.end());
    
    size_t n = sorted_times.size();
    if (n % 2 == 0) {
        return (sorted_times[n/2 - 1] + sorted_times[n/2]) / 2.0;
    } else {
        return sorted_times[n/2];
    }
}

double BenchmarkResult::p99_latency() const {
    if (per_operation_times.empty()) return 0.0;
    
    std::vector<double> sorted_times = per_operation_times;
    std::sort(sorted_times.begin(), sorted_times.end());
    
    size_t idx = static_cast<size_t>(0.99 * sorted_times.size());
    return sorted_times[std::min(idx, sorted_times.size() - 1)];
}

double BenchmarkResult::std_dev_latency() const {
    if (per_operation_times.empty()) return 0.0;
    
    double mean = mean_latency();
    double variance = 0.0;
    
    for (double time : per_operation_times) {
        variance += (time - mean) * (time - mean);
    }
    
    variance /= per_operation_times.size();
    return std::sqrt(variance);
}

// WorkloadGenerator implementation
WorkloadGenerator::WorkloadGenerator(const Dataset& dataset, const WorkloadConfig& config)
    : dataset_(dataset)
    , config_(config)
    , rng_(config.random_seed)
    , id_dist_(0, dataset.size() - 1)
    , ratio_dist_(0.0, 1.0) {
}

std::vector<UpdateOperation> WorkloadGenerator::generate_updates() {
    std::vector<UpdateOperation> operations;
    operations.reserve(config_.num_updates);
    
    for (size_t i = 0; i < config_.num_updates; ++i) {
        double rand_val = ratio_dist_(rng_);
        UpdateType op_type;
        
        if (rand_val < config_.insert_ratio) {
            op_type = UpdateType::INSERT;
        } else if (rand_val < config_.insert_ratio + config_.update_ratio) {
            op_type = UpdateType::UPDATE;
        } else {
            op_type = UpdateType::DELETE;
        }
        
        size_t vector_id = get_random_vector_id();
        
        if (op_type == UpdateType::DELETE) {
            operations.emplace_back(op_type, vector_id);
        } else {
            Vector new_vector = generate_random_vector();
            operations.emplace_back(op_type, vector_id, new_vector);
        }
    }
    
    return operations;
}

std::vector<Vector> WorkloadGenerator::generate_queries() {
    std::vector<Vector> queries;
    queries.reserve(config_.num_queries);
    
    for (size_t i = 0; i < config_.num_queries; ++i) {
        queries.push_back(generate_random_vector());
    }
    
    return queries;
}

std::vector<size_t> WorkloadGenerator::generate_ground_truth_ids() {
    std::vector<size_t> ids;
    ids.reserve(config_.num_updates);
    
    for (size_t i = 0; i < config_.num_updates; ++i) {
        ids.push_back(get_random_vector_id());
    }
    
    return ids;
}

Vector WorkloadGenerator::generate_random_vector() {
    std::vector<float> data(dataset_.dimension());
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    for (float& val : data) {
        val = dist(rng_);
    }
    
    return Vector(std::move(data));
}

size_t WorkloadGenerator::get_random_vector_id() {
    return id_dist_(rng_);
}

// BenchmarkRunner implementation
BenchmarkRunner::BenchmarkRunner(const BenchmarkConfig& config) : config_(config) {
    load_dataset();
}

void BenchmarkRunner::run_all_benchmarks() {
    std::cout << "Starting benchmark suite with " << config_.algorithms.size() 
              << " algorithms and " << config_.workloads.size() << " workloads\n";
    
    for (const auto& algorithm_name : config_.algorithms) {
        std::cout << "\n=== Testing algorithm: " << algorithm_name << " ===\n";
        
        for (size_t workload_idx = 0; workload_idx < config_.workloads.size(); ++workload_idx) {
            const auto& workload = config_.workloads[workload_idx];
            std::string workload_name = "workload_" + std::to_string(workload_idx);
            
            std::cout << "Running workload: " << workload_name << "\n";
            
            // Run multiple times for statistical significance
            std::vector<BenchmarkResult> run_results;
            
            for (size_t run = 0; run < config_.num_runs; ++run) {
                std::cout << "  Run " << (run + 1) << "/" << config_.num_runs << "... ";
                
                try {
                    run_single_benchmark(algorithm_name, workload);
                    std::cout << "completed\n";
                } catch (const std::exception& e) {
                    std::cout << "failed: " << e.what() << "\n";
                    continue;
                }
            }
        }
    }
    
    std::cout << "\nBenchmark suite completed. Results saved to " << config_.output_dir << "\n";
}

void BenchmarkRunner::run_single_benchmark(const std::string& algorithm_name, 
                                         const WorkloadConfig& workload) {
    // Create adapter
    auto adapter = AdapterFactory::instance().create_adapter(algorithm_name);
    if (!adapter) {
        throw std::runtime_error("Failed to create adapter for algorithm: " + algorithm_name);
    }
    
    // Load algorithm configuration
    auto& config_manager = ConfigManager::instance();
    auto algo_config = config_manager.get_algorithm_config(algorithm_name);
    adapter->set_parameters(algo_config.parameters);
    
    // Build initial index
    std::cout << "    Building initial index... ";
    auto build_start = std::chrono::high_resolution_clock::now();
    adapter->build_index(dataset_);
    auto build_end = std::chrono::high_resolution_clock::now();
    
    auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
    std::cout << "completed (" << build_time.count() << "ms)\n";
    
    // Generate workload
    WorkloadGenerator generator(dataset_, workload);
    auto operations = generator.generate_updates();
    auto queries = generator.generate_queries();
    
    // Reset metrics
    adapter->reset_metrics();
    
    // Run benchmark
    std::string workload_name = "benchmark_workload";
    auto result = run_workload(*adapter, workload, workload_name);
    
    // Store result
    results_.push_back(result);
}

BenchmarkResult BenchmarkRunner::run_workload(VectorIndexAdapter& adapter,
                                             const WorkloadConfig& workload,
                                             const std::string& workload_name) {
    BenchmarkResult result;
    result.algorithm_name = adapter.get_algorithm_name();
    result.workload_name = workload_name;
    result.timestamp = std::chrono::system_clock::now();
    
    // Generate workload operations
    WorkloadGenerator generator(dataset_, workload);
    auto operations = generator.generate_updates();
    auto queries = generator.generate_queries();
    
    std::cout << "    Executing " << operations.size() << " operations... ";
    
    // Execute operations and measure performance
    std::vector<double> operation_times;
    operation_times.reserve(operations.size());
    
    // Interleave search queries if configured
    size_t query_idx = 0;
    
    for (size_t i = 0; i < operations.size(); ++i) {
        const auto& op = operations[i];
        
        // Perform operation and measure time
        auto op_start = std::chrono::high_resolution_clock::now();
        
        try {
            switch (op.type) {
                case UpdateType::INSERT:
                    adapter.insert_vector(op.new_vector, op.vector_id);
                    break;
                case UpdateType::UPDATE:
                    adapter.update_vector(op.vector_id, op.new_vector);
                    break;
                case UpdateType::DELETE:
                    adapter.delete_vector(op.vector_id);
                    break;
            }
        } catch (const std::exception& e) {
            std::cout << "\n    Operation failed: " << e.what() << "\n";
            continue;
        }
        
        auto op_end = std::chrono::high_resolution_clock::now();
        auto op_time = std::chrono::duration_cast<std::chrono::microseconds>(op_end - op_start);
        operation_times.push_back(op_time.count() / 1000.0); // Convert to ms
        
        // Interleave search queries
        if (workload.interleave_search && 
            query_idx < queries.size() && 
            (i % static_cast<size_t>(1.0 / workload.search_ratio) == 0)) {
            
            try {
                auto search_result = adapter.search(queries[query_idx], workload.k);
                query_idx++;
            } catch (const std::exception& e) {
                // Search failures are logged but don't stop the benchmark
                std::cout << "\n    Search failed: " << e.what() << "\n";
            }
        }
    }
    
    std::cout << "completed\n";
    
    // Collect final metrics
    result.metrics = adapter.get_metrics();
    result.per_operation_times = operation_times;
    
    // Measure recall if enabled and ground truth is available
    if (config_.measure_recall && !config_.ground_truth_path.empty()) {
        std::cout << "    Measuring recall... ";
        result.recall_at_k = measure_recall(adapter, queries, workload.k);
        std::cout << "R@" << workload.k << " = " << std::fixed << std::setprecision(3) 
                  << result.recall_at_k << "\n";
    }
    
    return result;
}

void BenchmarkRunner::load_dataset() {
    std::cout << "Loading dataset from: " << config_.dataset_path << "\n";
    
    try {
        dataset_ = utils::load_dataset(config_.dataset_path);
        std::cout << "Dataset loaded: " << dataset_.size() << " vectors, " 
                  << dataset_.dimension() << "D\n";
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to load dataset: " + std::string(e.what()));
    }
}

double BenchmarkRunner::measure_recall(VectorIndexAdapter& adapter,
                                     const std::vector<Vector>& queries,
                                     size_t k) {
    // Load ground truth
    auto ground_truth = utils::load_ground_truth(config_.ground_truth_path);
    
    if (ground_truth.empty() || queries.size() > ground_truth.size()) {
        return 0.0; // No ground truth available
    }
    
    double total_recall = 0.0;
    size_t valid_queries = 0;
    
    for (size_t i = 0; i < std::min(queries.size(), ground_truth.size()); ++i) {
        try {
            auto result = adapter.search(queries[i], k);
            
            if (!result.neighbors.empty()) {
                double recall = utils::calculate_recall(result.neighbors, ground_truth[i], k);
                total_recall += recall;
                valid_queries++;
            }
        } catch (const std::exception& e) {
            // Skip failed queries
            continue;
        }
    }
    
    return valid_queries > 0 ? total_recall / valid_queries : 0.0;
}

void BenchmarkRunner::save_results(const std::string& filename) const {
    utils::create_directory(config_.output_dir);
    
    std::string full_path = config_.output_dir + "/" + filename;
    std::ofstream file(full_path);
    
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file for writing: " + full_path);
    }
    
    // Write CSV header
    file << "algorithm,workload,timestamp,";
    file << "update_latency_ms,insert_latency_ms,delete_latency_ms,";
    file << "throughput_ops_per_sec,memory_usage_bytes,build_time_sec,";
    file << "recall_at_k,mean_latency,median_latency,p99_latency,std_dev_latency\n";
    
    // Write results
    for (const auto& result : results_) {
        file << result.algorithm_name << "," << result.workload_name << ",";
        
        // Format timestamp
        auto time_t = std::chrono::system_clock::to_time_t(result.timestamp);
        file << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S") << ",";
        
        // Metrics
        file << result.metrics.update_latency_ms << ","
             << result.metrics.insert_latency_ms << ","
             << result.metrics.delete_latency_ms << ","
             << result.metrics.throughput_ops_per_sec << ","
             << result.metrics.memory_usage_bytes << ","
             << result.metrics.build_time_sec << ","
             << result.recall_at_k << ","
             << result.mean_latency() << ","
             << result.median_latency() << ","
             << result.p99_latency() << ","
             << result.std_dev_latency() << "\n";
    }
    
    file.close();
    std::cout << "Results saved to: " << full_path << "\n";
}

void BenchmarkRunner::generate_report() const {
    std::string report_path = config_.output_dir + "/benchmark_report.txt";
    std::ofstream report(report_path);
    
    if (!report.is_open()) {
        std::cout << "Failed to create benchmark report\n";
        return;
    }
    
    report << "Vector Update Benchmark Report\n";
    report << "==============================\n\n";
    
    report << "Configuration:\n";
    report << "- Dataset: " << config_.dataset_path << "\n";
    report << "- Algorithms: " << config_.algorithms.size() << "\n";
    report << "- Workloads: " << config_.workloads.size() << "\n";
    report << "- Runs per test: " << config_.num_runs << "\n\n";
    
    // Group results by algorithm
    std::map<std::string, std::vector<BenchmarkResult>> by_algorithm;
    for (const auto& result : results_) {
        by_algorithm[result.algorithm_name].push_back(result);
    }
    
    report << "Results Summary:\n";
    report << "----------------\n";
    
    for (const auto& [algorithm, results] : by_algorithm) {
        if (results.empty()) continue;
        
        report << "\n" << algorithm << ":\n";
        
        // Calculate averages
        double avg_update_latency = 0.0;
        double avg_throughput = 0.0;
        double avg_recall = 0.0;
        
        for (const auto& result : results) {
            avg_update_latency += result.metrics.update_latency_ms;
            avg_throughput += result.metrics.throughput_ops_per_sec;
            avg_recall += result.recall_at_k;
        }
        
        avg_update_latency /= results.size();
        avg_throughput /= results.size();
        avg_recall /= results.size();
        
        report << "  Average Update Latency: " << std::fixed << std::setprecision(2) 
               << avg_update_latency << " ms\n";
        report << "  Average Throughput: " << std::fixed << std::setprecision(2) 
               << avg_throughput << " ops/sec\n";
        report << "  Average Recall@10: " << std::fixed << std::setprecision(3) 
               << avg_recall << "\n";
    }
    
    report.close();
    std::cout << "Benchmark report saved to: " << report_path << "\n";
}

} // namespace vub