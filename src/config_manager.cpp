#include "config_manager.hpp"
#include <iostream>
#include <fstream>

namespace vub {

ConfigManager& ConfigManager::instance() {
    static ConfigManager manager;
    return manager;
}

void ConfigManager::load_configs(const std::string& config_dir) {
    std::cout << "Loading configurations from: " << config_dir << std::endl;
    
    // For now, just create empty configurations
    // TODO: Implement YAML parsing when yaml-cpp is available
    
    // Load algorithms config
    load_algorithms_config(config_dir + "/algorithms.yaml");
    
    // Load datasets config  
    load_datasets_config(config_dir + "/datasets.yaml");
    
    // Load experiments config
    load_experiments_config(config_dir + "/experiments.yaml");
}

ConfigManager::AlgorithmConfig ConfigManager::get_algorithm_config(const std::string& name) const {
    for (const auto& algo : algorithms_) {
        if (algo.name == name) {
            return algo;
        }
    }
    
    // Return default if not found
    AlgorithmConfig config;
    config.name = name;
    config.type = name;
    config.enabled = true;
    return config;
}

ConfigManager::DatasetConfig ConfigManager::get_dataset_config(const std::string& name) const {
    for (const auto& dataset : datasets_) {
        if (dataset.name == name) {
            return dataset;
        }
    }
    
    // Return default if not found
    DatasetConfig config;
    config.name = name;
    config.path = "datasets/" + name;
    config.format = "bin";
    return config;
}

ConfigManager::ExperimentConfig ConfigManager::get_experiment_config(const std::string& name) const {
    for (const auto& exp : experiments_) {
        if (exp.name == name) {
            return exp;
        }
    }
    
    // Return default if not found
    ExperimentConfig config;
    config.name = name;
    config.algorithms = {"test_algorithm"};
    config.datasets = {"test_dataset"};
    config.num_runs = 1;
    config.measure_recall = true;
    return config;
}

void ConfigManager::load_algorithms_config(const std::string& file_path) {
    std::cout << "Loading algorithms config: " << file_path << std::endl;
    
    // Simple fallback configuration
    AlgorithmConfig diskann_config;
    diskann_config.name = "diskann";
    diskann_config.type = "diskann";
    diskann_config.enabled = true;
    diskann_config.description = "DiskANN algorithm";
    algorithms_.push_back(diskann_config);
    
    AlgorithmConfig wolverine_config;
    wolverine_config.name = "wolverine";
    wolverine_config.type = "wolverine";
    wolverine_config.enabled = true;
    wolverine_config.description = "Wolverine algorithm";
    algorithms_.push_back(wolverine_config);
}

void ConfigManager::load_datasets_config(const std::string& file_path) {
    std::cout << "Loading datasets config: " << file_path << std::endl;
    
    // Simple fallback configuration
    DatasetConfig synthetic_config;
    synthetic_config.name = "synthetic_test";
    synthetic_config.path = "datasets/synthetic_test.bin";
    synthetic_config.format = "bin";
    synthetic_config.size = 10000;
    synthetic_config.dimension = 128;
    datasets_.push_back(synthetic_config);
}

void ConfigManager::load_experiments_config(const std::string& file_path) {
    std::cout << "Loading experiments config: " << file_path << std::endl;
    
    try {
        YAML::Node config = YAML::LoadFile(file_path);
        
        if (config["experiments"]) {
            for (const auto& exp_node : config["experiments"]) {
                ExperimentConfig exp_config;
                exp_config.name = exp_node["name"].as<std::string>();
                
                if (exp_node["algorithms"]) {
                    for (const auto& algo : exp_node["algorithms"]) {
                        exp_config.algorithms.push_back(algo.as<std::string>());
                    }
                }
                
                if (exp_node["datasets"]) {
                    for (const auto& dataset : exp_node["datasets"]) {
                        exp_config.datasets.push_back(dataset.as<std::string>());
                    }
                }
                
                if (exp_node["num_runs"]) {
                    exp_config.num_runs = exp_node["num_runs"].as<size_t>();
                }
                
                if (exp_node["measure_recall"]) {
                    exp_config.measure_recall = exp_node["measure_recall"].as<bool>();
                }
                
                experiments_.push_back(exp_config);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error loading experiments config: " << e.what() << std::endl;
        
        // Fallback configuration
        ExperimentConfig basic_config;
        basic_config.name = "basic_test";
        basic_config.algorithms = {"mnru", "wolverine", "diskann", "cleann", "hnsw"};
        basic_config.datasets = {"synthetic_test"};
        basic_config.num_runs = 1;
        basic_config.measure_recall = true;
        experiments_.push_back(basic_config);
    }
}

} // namespace vub
