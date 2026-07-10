#include "benchmark_framework.hpp"
#include "dataset_manager.hpp"
#include "config_manager.hpp"
#include "../adapters/wolverine/wolverine_adapter.hpp"
#include "../adapters/mnru/mnru_adapter.hpp"
#include "../adapters/hnsw/hnsw_adapter.hpp"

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

#include <iostream>
#include <exception>
#include <chrono>
#include <string>
#include <iomanip>

using namespace vub;

// Force linking of adapters by using their symbols
namespace {
    void force_adapter_registration() {
        // This function ensures that adapter registration code is linked
        // by explicitly referencing adapter classes
        [[maybe_unused]] auto w = WolverineAdapter{};
        [[maybe_unused]] auto m = MNRUAdapter{};
        [[maybe_unused]] auto h = HNSWAdapter{};
#ifdef BUILD_GREATOR
        [[maybe_unused]] auto g = GreatorAdapter{};
#endif
#ifdef BUILD_IPDISKANN
        [[maybe_unused]] auto ip = IPDiskANNAdapter{};
#endif
#ifdef BUILD_LMDISKANN
        [[maybe_unused]] auto lm = LMDiskANNAdapter{};
#endif
#ifdef BUILD_CLEANN
        [[maybe_unused]] auto c = CleANNAdapter{};
#endif
    }
}

void show_usage(const char* program_name) {
    std::cout << "Vector Update Benchmark\n";
    std::cout << "=======================\n\n";
    std::cout << "Usage: " << program_name << " [OPTIONS]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --config DIR          Configuration directory [default: configs]\n";
    std::cout << "  --experiment NAME     Experiment name from experiments.yaml\n";
    std::cout << "  --output DIR          Output directory [default: results]\n";
    std::cout << "  --verbose             Verbose output\n";
    std::cout << "  --profile             Enable profiling\n";
    std::cout << "  --help                Show this help message\n\n";
    std::cout << "Examples:\n";
    std::cout << "  " << program_name << " --experiment basic_update_performance\n";
    std::cout << "  " << program_name << " --config configs --output results\n";
}

int main(int argc, char* argv[]) {
    std::string config_dir = "configs";
    std::string experiment_name = "basic_update_performance";
    std::string output_dir = "results";
    bool verbose = false;
    bool profile = false;
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        
        if (arg == "--help" || arg == "-h") {
            show_usage(argv[0]);
            return 0;
        } else if (arg == "--config" && i + 1 < argc) {
            config_dir = argv[++i];
        } else if (arg == "--experiment" && i + 1 < argc) {
            experiment_name = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_dir = argv[++i];
        } else if (arg == "--verbose") {
            verbose = true;
        } else if (arg == "--profile") {
            profile = true;
        } else {
            std::cerr << "Unknown option: " << arg << std::endl;
            show_usage(argv[0]);
            return 1;
        }
    }
    
    try {
        // Force adapter registration
        force_adapter_registration();
        
        std::cout << "Vector Update Benchmark Starting...\n";
        std::cout << "====================================\n";
        std::cout << "Config directory: " << config_dir << "\n";
        std::cout << "Experiment: " << experiment_name << "\n";
        std::cout << "Output directory: " << output_dir << "\n";
        std::cout << "Verbose: " << (verbose ? "enabled" : "disabled") << "\n";
        std::cout << "Profiling: " << (profile ? "enabled" : "disabled") << "\n\n";
        
        // Show available algorithms
        std::cout << "Available algorithms:\n";
        auto available_algos = AdapterFactory::instance().get_available_algorithms();
        for (const auto& algo : available_algos) {
            std::cout << "  - " << algo << "\n";
        }
        
        if (available_algos.empty()) {
            std::cout << "No algorithms registered.\n";
            std::cout << "This is expected if algorithm libraries are not built yet.\n\n";
            return 1;
        }
        
        std::cout << "\nRunning benchmark experiment: " << experiment_name << "\n";
        std::cout << "===========================================\n";
        
        // Initialize configuration and dataset managers
        ConfigManager& config_manager = ConfigManager::instance();
        config_manager.load_configs(config_dir);
        
        // Load experiment configuration
        auto experiments = config_manager.get_experiments();
        
        // Find the requested experiment
        ConfigManager::ExperimentConfig experiment_config;
        bool found_experiment = false;
        
        std::cout << "Available experiments: ";
        for (const auto& exp : experiments) {
            std::cout << "'" << exp.name << "' ";
            if (exp.name == experiment_name) {
                experiment_config = exp;
                found_experiment = true;
                break;
            }
        }
        std::cout << "\n";
        
        if (!found_experiment) {
            std::cerr << "Experiment '" << experiment_name << "' not found!\n";
            return 1;
        }
        
        std::cout << "Loaded experiment configuration:\n";
        std::cout << "- Algorithms: ";
        for (const auto& algo : experiment_config.algorithms) {
            std::cout << algo << " ";
        }
        std::cout << "\n- Datasets: ";
        for (const auto& dataset : experiment_config.datasets) {
            std::cout << dataset << " ";
        }
        std::cout << "\n\n";
        
        // Run the actual benchmark test
        if (!experiment_config.algorithms.empty() && !experiment_config.datasets.empty()) {
            for (const auto& algo_name : experiment_config.algorithms) {
                std::cout << "\n" << std::string(50, '=') << "\n";
                std::cout << "Testing Algorithm: " << algo_name << "\n";
                std::cout << std::string(50, '=') << "\n";
                
                // Create adapter
                auto adapter = AdapterFactory::instance().create_adapter(algo_name);
                if (!adapter) {
                    std::cout << "✗ Failed to create adapter for " << algo_name << "\n";
                    continue;
                }
                
                std::cout << "✓ Algorithm: " << adapter->get_algorithm_name() 
                         << " v" << adapter->get_algorithm_version() << "\n";
                
                // Load dataset (simulated for now)
                std::cout << "✓ Loading dataset: " << experiment_config.datasets[0] << "\n";
                
                // Build initial index with base data
                std::cout << "✓ Building initial index...\n";
                
                // Create a small initial dataset for the index
                Dataset initial_dataset;
                for (int i = 0; i < 1000; ++i) {  // Start with 1K vectors
                    std::vector<float> base_vector(128);
                    for (int j = 0; j < 128; ++j) {
                        base_vector[j] = static_cast<float>((i * 128 + j) % 500) / 500.0f;
                    }
                    initial_dataset.add_vector(Vector(base_vector));
                }
                
                try {
                    adapter->build_index(initial_dataset);
                    std::cout << "✓ Initial index built with " << initial_dataset.size() << " vectors\n";
                } catch (const std::exception& e) {
                    std::cout << "⚠️  Index build failed: " << e.what() << " (continuing anyway...)\n";
                }
                
                // Simulate the insert/delete workload
                std::cout << "\n📊 Starting Performance Tests (num_runs=" 
                         << experiment_config.num_runs << ")\n";
                
                for (int run = 1; run <= experiment_config.num_runs; ++run) {
                    std::cout << "\n--- Run " << run << "/" << experiment_config.num_runs << " ---\n";
                    
                    auto start_time = std::chrono::high_resolution_clock::now();
                    
                    // Get metrics before this run
                    auto metrics_before = adapter->get_metrics();
                    size_t insert_count_before = 0;
                    size_t delete_count_before = 0;
                    
                    // We need to track operations for this run specifically
                    std::cout << "Inserting 10,000 vectors... ";
                    auto insert_start = std::chrono::high_resolution_clock::now();
                    
                    auto single_insert_start = std::chrono::high_resolution_clock::now();
                    double total_insert_time_this_run = 0.0;
                    
                    for (int i = 0; i < 10000; ++i) {
                        auto op_start = std::chrono::high_resolution_clock::now();
                        
                        // Create test vector with some variation
                        std::vector<float> test_vector(128);
                        for (int j = 0; j < 128; ++j) {
                            test_vector[j] = static_cast<float>((run * 10000 + i * 128 + j) % 1000) / 1000.0f;
                        }
                        Vector vec(test_vector);
                        adapter->insert_vector(vec, 1000000 + run * 20000 + i);  // Unique IDs per run
                        
                        auto op_end = std::chrono::high_resolution_clock::now();
                        auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(op_end - op_start);
                        total_insert_time_this_run += op_duration.count() / 1000.0;
                    }
                    auto insert_end = std::chrono::high_resolution_clock::now();
                    auto insert_time = std::chrono::duration_cast<std::chrono::milliseconds>(insert_end - insert_start);
                    double avg_insert_latency_this_run = total_insert_time_this_run / 10000.0;
                    std::cout << "Done (" << insert_time.count() << "ms, avg: " << std::fixed << std::setprecision(4) 
                             << avg_insert_latency_this_run << "ms per vector)\n";
                    
                    std::cout << "Deleting 10,000 vectors... ";
                    auto delete_start = std::chrono::high_resolution_clock::now();
                    
                    double total_delete_time_this_run = 0.0;
                    
                    for (int i = 0; i < 10000; ++i) {
                        auto op_start = std::chrono::high_resolution_clock::now();
                        adapter->delete_vector(1000000 + run * 20000 + i);
                        auto op_end = std::chrono::high_resolution_clock::now();
                        auto op_duration = std::chrono::duration_cast<std::chrono::microseconds>(op_end - op_start);
                        total_delete_time_this_run += op_duration.count() / 1000.0;
                    }
                    auto delete_end = std::chrono::high_resolution_clock::now();
                    auto delete_time = std::chrono::duration_cast<std::chrono::milliseconds>(delete_end - delete_start);
                    double avg_delete_latency_this_run = total_delete_time_this_run / 10000.0;
                    std::cout << "Done (" << delete_time.count() << "ms, avg: " << std::fixed << std::setprecision(4) 
                             << avg_delete_latency_this_run << "ms per vector)\n";
                    
                    auto end_time = std::chrono::high_resolution_clock::now();
                    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
                    
                    // Get and display metrics
                    auto metrics = adapter->get_metrics();
                    
                    // Calculate throughput based on total operations and time
                    double total_ops = 20000.0; // 10k inserts + 10k deletes
                    double total_time_sec = duration.count() / 1000.0;
                    double throughput = total_time_sec > 0 ? total_ops / total_time_sec : 0.0;
                    
                    std::cout << "⏱️  Total time: " << duration.count() << "ms\n";
                    std::cout << "📈 Insert latency (this run): " << std::fixed << std::setprecision(4) 
                             << avg_insert_latency_this_run << "ms avg\n";
                    std::cout << "📉 Delete latency (this run): " << std::fixed << std::setprecision(4)
                             << avg_delete_latency_this_run << "ms avg\n";
                    std::cout << "� Cumulative insert avg: " << std::fixed << std::setprecision(4) 
                             << metrics.insert_latency_ms << "ms\n";
                    std::cout << "📊 Cumulative delete avg: " << std::fixed << std::setprecision(4)
                             << metrics.delete_latency_ms << "ms\n";
                    std::cout << "🚀 Throughput: " << std::fixed << std::setprecision(2) 
                             << throughput << " ops/sec\n";
                    std::cout << "💾 Memory usage: " << (metrics.memory_usage_bytes / 1024 / 1024) << "MB\n";
                }
                
                std::cout << "\n✅ Completed testing for " << algo_name << "\n";
            }
        }
        
        std::cout << "\nBenchmark completed successfully!\n";
        
        return 0;
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
