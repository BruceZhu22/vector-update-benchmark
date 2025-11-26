#include "benchmark_framework.hpp"
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <map>
#include <sstream>

namespace vub {

PerformanceAnalyzer::PerformanceAnalyzer(const std::vector<BenchmarkResult>& results)
    : results_(results) {
}

void PerformanceAnalyzer::generate_summary_report(const std::string& output_file) const {
    std::ofstream file(output_file);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file for writing: " + output_file);
    }
    
    file << "Performance Analysis Summary Report\n";
    file << "===================================\n\n";
    
    // Group results by algorithm
    std::map<std::string, std::vector<BenchmarkResult>> by_algorithm;
    for (const auto& result : results_) {
        by_algorithm[result.algorithm_name].push_back(result);
    }
    
    // Overall statistics
    file << "Overall Statistics:\n";
    file << "-------------------\n";
    file << "Total test runs: " << results_.size() << "\n";
    file << "Algorithms tested: " << by_algorithm.size() << "\n\n";
    
    // Algorithm performance summary
    file << "Algorithm Performance Summary:\n";
    file << "------------------------------\n";
    file << std::left << std::setw(15) << "Algorithm"
         << std::setw(12) << "Avg Latency"
         << std::setw(15) << "Avg Throughput"
         << std::setw(12) << "Avg Recall"
         << std::setw(15) << "Memory (MB)" << "\n";
    file << std::string(70, '-') << "\n";
    
    for (const auto& [algorithm, results] : by_algorithm) {
        if (results.empty()) continue;
        
        // Calculate averages
        double avg_latency = 0.0;
        double avg_throughput = 0.0;
        double avg_recall = 0.0;
        double avg_memory = 0.0;
        
        for (const auto& result : results) {
            avg_latency += result.mean_latency();
            avg_throughput += result.metrics.throughput_ops_per_sec;
            avg_recall += result.recall_at_k;
            avg_memory += result.metrics.memory_usage_bytes / (1024.0 * 1024.0);
        }
        
        size_t count = results.size();
        avg_latency /= count;
        avg_throughput /= count;
        avg_recall /= count;
        avg_memory /= count;
        
        file << std::left << std::setw(15) << algorithm
             << std::setw(12) << std::fixed << std::setprecision(2) << avg_latency << " ms"
             << std::setw(15) << std::fixed << std::setprecision(1) << avg_throughput
             << std::setw(12) << std::fixed << std::setprecision(3) << avg_recall
             << std::setw(15) << std::fixed << std::setprecision(1) << avg_memory << "\n";
    }
    
    file << "\n";
    
    // Best performers
    file << "Best Performers:\n";
    file << "----------------\n";
    file << "Lowest Latency: " << get_best_algorithm_for_latency() << "\n";
    file << "Highest Throughput: " << get_best_algorithm_for_throughput() << "\n";
    file << "Highest Recall: " << get_best_algorithm_for_recall() << "\n\n";
    
    // Algorithm comparisons
    auto comparisons = compare_algorithms();
    if (!comparisons.empty()) {
        file << "Algorithm Comparisons:\n";
        file << "----------------------\n";
        
        for (const auto& comp : comparisons) {
            file << comp.algorithm1 << " vs " << comp.algorithm2 << ":\n";
            file << "  Latency improvement: " << std::fixed << std::setprecision(1) 
                 << comp.latency_improvement << "%\n";
            file << "  Throughput improvement: " << std::fixed << std::setprecision(1) 
                 << comp.throughput_improvement << "%\n";
            file << "  Recall difference: " << std::fixed << std::setprecision(3) 
                 << comp.recall_difference << "\n\n";
        }
    }
    
    file.close();
}

void PerformanceAnalyzer::generate_detailed_report(const std::string& output_file) const {
    std::ofstream file(output_file);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open file for writing: " + output_file);
    }
    
    file << "Detailed Performance Analysis Report\n";
    file << "====================================\n\n";
    
    // Detailed results for each algorithm
    std::map<std::string, std::vector<BenchmarkResult>> by_algorithm;
    for (const auto& result : results_) {
        by_algorithm[result.algorithm_name].push_back(result);
    }
    
    for (const auto& [algorithm, results] : by_algorithm) {
        file << "Algorithm: " << algorithm << "\n";
        file << std::string(algorithm.length() + 11, '=') << "\n\n";
        
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& result = results[i];
            
            file << "Test Run #" << (i + 1) << " - " << result.workload_name << ":\n";
            file << "  Timestamp: ";
            auto time_t = std::chrono::system_clock::to_time_t(result.timestamp);
            file << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S") << "\n";
            
            file << "  Performance Metrics:\n";
            file << "    Update Latency: " << std::fixed << std::setprecision(3) 
                 << result.metrics.update_latency_ms << " ms\n";
            file << "    Insert Latency: " << std::fixed << std::setprecision(3) 
                 << result.metrics.insert_latency_ms << " ms\n";
            file << "    Delete Latency: " << std::fixed << std::setprecision(3) 
                 << result.metrics.delete_latency_ms << " ms\n";
            file << "    Throughput: " << std::fixed << std::setprecision(2) 
                 << result.metrics.throughput_ops_per_sec << " ops/sec\n";
            file << "    Build Time: " << std::fixed << std::setprecision(2) 
                 << result.metrics.build_time_sec << " sec\n";
            
            file << "  Memory Usage:\n";
            file << "    Memory: " << std::fixed << std::setprecision(1) 
                 << result.metrics.memory_usage_bytes / (1024.0 * 1024.0) << " MB\n";
            file << "    Index Size: " << std::fixed << std::setprecision(1) 
                 << result.metrics.index_size_bytes / (1024.0 * 1024.0) << " MB\n";
            
            file << "  Search Quality:\n";
            file << "    Recall@k: " << std::fixed << std::setprecision(4) 
                 << result.recall_at_k << "\n";
            
            file << "  Latency Statistics:\n";
            file << "    Mean: " << std::fixed << std::setprecision(3) 
                 << result.mean_latency() << " ms\n";
            file << "    Median: " << std::fixed << std::setprecision(3) 
                 << result.median_latency() << " ms\n";
            file << "    P99: " << std::fixed << std::setprecision(3) 
                 << result.p99_latency() << " ms\n";
            file << "    Std Dev: " << std::fixed << std::setprecision(3) 
                 << result.std_dev_latency() << " ms\n\n";
        }
    }
    
    file.close();
}

void PerformanceAnalyzer::export_csv(const std::string& output_file) const {
    std::ofstream file(output_file);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open CSV file for writing: " + output_file);
    }
    
    write_csv_header(file);
    
    for (const auto& result : results_) {
        write_csv_row(file, result);
    }
    
    file.close();
}

std::string PerformanceAnalyzer::get_best_algorithm_for_latency() const {
    if (results_.empty()) return "N/A";
    
    auto min_it = std::min_element(results_.begin(), results_.end(),
        [](const BenchmarkResult& a, const BenchmarkResult& b) {
            return a.mean_latency() < b.mean_latency();
        });
    
    return min_it->algorithm_name;
}

std::string PerformanceAnalyzer::get_best_algorithm_for_throughput() const {
    if (results_.empty()) return "N/A";
    
    auto max_it = std::max_element(results_.begin(), results_.end(),
        [](const BenchmarkResult& a, const BenchmarkResult& b) {
            return a.metrics.throughput_ops_per_sec < b.metrics.throughput_ops_per_sec;
        });
    
    return max_it->algorithm_name;
}

std::string PerformanceAnalyzer::get_best_algorithm_for_recall() const {
    if (results_.empty()) return "N/A";
    
    auto max_it = std::max_element(results_.begin(), results_.end(),
        [](const BenchmarkResult& a, const BenchmarkResult& b) {
            return a.recall_at_k < b.recall_at_k;
        });
    
    return max_it->algorithm_name;
}

std::vector<PerformanceAnalyzer::AlgorithmComparison> PerformanceAnalyzer::compare_algorithms() const {
    std::vector<AlgorithmComparison> comparisons;
    
    // Group results by algorithm
    std::map<std::string, std::vector<BenchmarkResult>> by_algorithm;
    for (const auto& result : results_) {
        by_algorithm[result.algorithm_name].push_back(result);
    }
    
    // Compare each pair of algorithms
    auto algorithms = std::vector<std::string>();
    for (const auto& [name, _] : by_algorithm) {
        algorithms.push_back(name);
    }
    
    for (size_t i = 0; i < algorithms.size(); ++i) {
        for (size_t j = i + 1; j < algorithms.size(); ++j) {
            const auto& algo1 = algorithms[i];
            const auto& algo2 = algorithms[j];
            
            const auto& results1 = by_algorithm[algo1];
            const auto& results2 = by_algorithm[algo2];
            
            if (results1.empty() || results2.empty()) continue;
            
            // Calculate average metrics for each algorithm
            double avg_latency1 = 0.0, avg_throughput1 = 0.0, avg_recall1 = 0.0;
            double avg_latency2 = 0.0, avg_throughput2 = 0.0, avg_recall2 = 0.0;
            
            for (const auto& result : results1) {
                avg_latency1 += result.mean_latency();
                avg_throughput1 += result.metrics.throughput_ops_per_sec;
                avg_recall1 += result.recall_at_k;
            }
            avg_latency1 /= results1.size();
            avg_throughput1 /= results1.size();
            avg_recall1 /= results1.size();
            
            for (const auto& result : results2) {
                avg_latency2 += result.mean_latency();
                avg_throughput2 += result.metrics.throughput_ops_per_sec;
                avg_recall2 += result.recall_at_k;
            }
            avg_latency2 /= results2.size();
            avg_throughput2 /= results2.size();
            avg_recall2 /= results2.size();
            
            // Calculate improvements (algo1 vs algo2)
            AlgorithmComparison comp;
            comp.algorithm1 = algo1;
            comp.algorithm2 = algo2;
            
            if (avg_latency2 > 0) {
                comp.latency_improvement = ((avg_latency2 - avg_latency1) / avg_latency2) * 100.0;
            } else {
                comp.latency_improvement = 0.0;
            }
            
            if (avg_throughput2 > 0) {
                comp.throughput_improvement = ((avg_throughput1 - avg_throughput2) / avg_throughput2) * 100.0;
            } else {
                comp.throughput_improvement = 0.0;
            }
            
            comp.recall_difference = avg_recall1 - avg_recall2;
            
            comparisons.push_back(comp);
        }
    }
    
    return comparisons;
}

void PerformanceAnalyzer::write_csv_header(std::ofstream& file) const {
    file << "algorithm,workload,timestamp,"
         << "update_latency_ms,insert_latency_ms,delete_latency_ms,"
         << "throughput_ops_per_sec,memory_usage_bytes,index_size_bytes,"
         << "build_time_sec,recall_at_k,"
         << "mean_latency_ms,median_latency_ms,p99_latency_ms,std_dev_latency_ms\n";
}

void PerformanceAnalyzer::write_csv_row(std::ofstream& file, const BenchmarkResult& result) const {
    file << result.algorithm_name << ","
         << result.workload_name << ",";
    
    // Format timestamp as ISO string
    auto time_t = std::chrono::system_clock::to_time_t(result.timestamp);
    std::stringstream ss;
    ss << std::put_time(std::gmtime(&time_t), "%Y-%m-%dT%H:%M:%SZ");
    file << ss.str() << ",";
    
    // Performance metrics
    file << result.metrics.update_latency_ms << ","
         << result.metrics.insert_latency_ms << ","
         << result.metrics.delete_latency_ms << ","
         << result.metrics.throughput_ops_per_sec << ","
         << result.metrics.memory_usage_bytes << ","
         << result.metrics.index_size_bytes << ","
         << result.metrics.build_time_sec << ","
         << result.recall_at_k << ","
         << result.mean_latency() << ","
         << result.median_latency() << ","
         << result.p99_latency() << ","
         << result.std_dev_latency() << "\n";
}

} // namespace vub
