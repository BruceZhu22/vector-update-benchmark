#pragma once

#include <string>
#include <unordered_map>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace vub {

/**
 * @brief Configuration manager for loading and managing YAML configs
 */
class ConfigManager {
public:
    static ConfigManager& instance() {
        static ConfigManager manager;
        return manager;
    }
    
    void load_configs(const std::string& config_dir);
    
    // Algorithm configurations
    struct AlgorithmConfig {
        std::string name;
        std::string type;  // diskann, fresh_diskann, mnru, wolverine, etc.
        std::unordered_map<std::string, std::string> parameters;
        bool enabled = true;
        std::string description;
    };
    
    // Dataset configurations  
    struct DatasetConfig {
        std::string name;
        std::string path;
        std::string format; // bin, fvecs, etc.
        size_t size = 0;
        size_t dimension = 0;
        std::string ground_truth_path;
        std::string description;
    };
    
    // Experiment configurations
    struct ExperimentConfig {
        std::string name;
        std::vector<std::string> algorithms;
        std::vector<std::string> datasets;
        std::vector<std::string> workloads;
        std::string output_dir = "results";
        size_t num_runs = 3;
        bool measure_recall = true;
    };
    
    const std::vector<AlgorithmConfig>& get_algorithms() const { return algorithms_; }
    const std::vector<DatasetConfig>& get_datasets() const { return datasets_; }
    const std::vector<ExperimentConfig>& get_experiments() const { return experiments_; }
    
    AlgorithmConfig get_algorithm_config(const std::string& name) const;
    DatasetConfig get_dataset_config(const std::string& name) const;
    ExperimentConfig get_experiment_config(const std::string& name) const;
    
private:
    std::vector<AlgorithmConfig> algorithms_;
    std::vector<DatasetConfig> datasets_;
    std::vector<ExperimentConfig> experiments_;
    
    void load_algorithms_config(const std::string& file_path);
    void load_datasets_config(const std::string& file_path);
    void load_experiments_config(const std::string& file_path);
};

} // namespace vub