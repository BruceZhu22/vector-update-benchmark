#pragma once

#include "vector_index_adapter.hpp"
#include <string>
#include <vector>
#include <map>

namespace vub {

/**
 * @brief Dataset manager for handling multiple datasets
 */
class DatasetManager {
public:
    static DatasetManager& instance() {
        static DatasetManager manager;
        return manager;
    }
    
    // Dataset registration and loading
    void register_dataset(const std::string& name, const std::string& path, 
                         const std::string& format);
    
    void load_dataset(const std::string& name);
    void load_all_datasets();
    void unload_dataset(const std::string& name);
    void unload_all_datasets();
    
    // Dataset access
    const Dataset& get_dataset(const std::string& name) const;
    bool has_dataset(const std::string& name) const;
    std::vector<std::string> get_available_datasets() const;
    
    // Dataset operations
    void preprocess_dataset(const std::string& name, bool normalize = false, 
                           bool center = false, size_t pca_dims = 0);
    
    Dataset create_subset(const std::string& name, size_t start_idx, size_t count) const;
    
    // Synthetic dataset generation
    void generate_synthetic_dataset(const std::string& name, size_t num_vectors,
                                  size_t dimension, const std::string& distribution,
                                  uint32_t seed = 42);
    
    // Dataset statistics
    struct DatasetStats {
        std::string name;
        size_t num_vectors;
        size_t dimension;
        double mean_norm;
        double std_norm;
        size_t memory_usage_bytes;
        std::string file_path;
        std::string format;
    };
    
    DatasetStats get_dataset_stats(const std::string& name) const;
    
    // Ground truth management
    void register_ground_truth(const std::string& dataset_name, 
                              const std::string& gt_path);
    std::vector<std::vector<size_t>> get_ground_truth(const std::string& dataset_name) const;
    
    // Query sets management
    void register_query_set(const std::string& dataset_name,
                           const std::string& query_path);
    const Dataset& get_query_set(const std::string& dataset_name) const;
    
private:
    DatasetManager() = default;
    
    struct DatasetInfo {
        std::string name;
        std::string path;
        std::string format;
        bool loaded = false;
        Dataset data;
        std::string ground_truth_path;
        Dataset query_set;
        bool has_queries = false;
    };
    
    std::map<std::string, DatasetInfo> datasets_;
    
    void validate_dataset_name(const std::string& name) const;
    DatasetInfo& get_dataset_info(const std::string& name);
    const DatasetInfo& get_dataset_info(const std::string& name) const;
};

/**
 * @brief Dataset preprocessing utilities
 */
namespace preprocessing {

/**
 * @brief Normalize vectors to unit length
 */
void normalize_dataset(Dataset& dataset);

/**
 * @brief Center dataset by subtracting mean
 */
void center_dataset(Dataset& dataset);

/**
 * @brief Apply PCA dimensionality reduction
 */
Dataset apply_pca(const Dataset& dataset, size_t target_dimension);

/**
 * @brief Calculate dataset statistics
 */
struct DatasetStatistics {
    std::vector<double> mean;
    std::vector<double> std_dev;
    double mean_norm;
    double std_norm;
    size_t intrinsic_dimension;
};

DatasetStatistics calculate_statistics(const Dataset& dataset);

/**
 * @brief Estimate intrinsic dimensionality using MLE
 */
size_t estimate_intrinsic_dimension(const Dataset& dataset, size_t sample_size = 1000);

} // namespace preprocessing

} // namespace vub