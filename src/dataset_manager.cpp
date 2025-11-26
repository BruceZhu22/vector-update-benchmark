#include "dataset_manager.hpp"
#include "benchmark_framework.hpp"
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <random>

namespace vub {

void DatasetManager::register_dataset(const std::string& name, const std::string& path, 
                                     const std::string& format) {
    DatasetInfo info;
    info.name = name;
    info.path = path;
    info.format = format;
    info.loaded = false;
    
    datasets_[name] = std::move(info);
    
    std::cout << "Registered dataset: " << name << " (" << format << ") from " << path << "\n";
}

void DatasetManager::load_dataset(const std::string& name) {
    validate_dataset_name(name);
    
    auto& info = get_dataset_info(name);
    if (info.loaded) {
        std::cout << "Dataset " << name << " is already loaded\n";
        return;
    }
    
    std::cout << "Loading dataset: " << name << " from " << info.path << "\n";
    
    try {
        info.data = utils::load_dataset(info.path);
        info.loaded = true;
        
        std::cout << "Successfully loaded dataset " << name << ": " 
                  << info.data.size() << " vectors, " << info.data.dimension() << "D\n";
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to load dataset " + name + ": " + e.what());
    }
}

void DatasetManager::load_all_datasets() {
    for (auto& [name, info] : datasets_) {
        if (!info.loaded) {
            try {
                load_dataset(name);
            } catch (const std::exception& e) {
                std::cerr << "Failed to load dataset " << name << ": " << e.what() << "\n";
            }
        }
    }
}

void DatasetManager::unload_dataset(const std::string& name) {
    validate_dataset_name(name);
    
    auto& info = get_dataset_info(name);
    if (!info.loaded) {
        std::cout << "Dataset " << name << " is not loaded\n";
        return;
    }
    
    info.data = Dataset(); // Clear the data
    info.loaded = false;
    
    std::cout << "Unloaded dataset: " << name << "\n";
}

void DatasetManager::unload_all_datasets() {
    for (auto& [name, info] : datasets_) {
        if (info.loaded) {
            unload_dataset(name);
        }
    }
}

const Dataset& DatasetManager::get_dataset(const std::string& name) const {
    const auto& info = get_dataset_info(name);
    if (!info.loaded) {
        throw std::runtime_error("Dataset " + name + " is not loaded");
    }
    return info.data;
}

bool DatasetManager::has_dataset(const std::string& name) const {
    return datasets_.find(name) != datasets_.end();
}

std::vector<std::string> DatasetManager::get_available_datasets() const {
    std::vector<std::string> names;
    names.reserve(datasets_.size());
    
    for (const auto& [name, info] : datasets_) {
        names.push_back(name);
    }
    
    return names;
}

void DatasetManager::preprocess_dataset(const std::string& name, bool normalize, 
                                      bool center, size_t pca_dims) {
    validate_dataset_name(name);
    
    auto& info = get_dataset_info(name);
    if (!info.loaded) {
        throw std::runtime_error("Dataset " + name + " is not loaded");
    }
    
    std::cout << "Preprocessing dataset " << name << ":\n";
    
    if (center) {
        std::cout << "  - Centering data\n";
        preprocessing::center_dataset(info.data);
    }
    
    if (normalize) {
        std::cout << "  - Normalizing vectors\n";
        preprocessing::normalize_dataset(info.data);
    }
    
    if (pca_dims > 0 && pca_dims < info.data.dimension()) {
        std::cout << "  - Applying PCA: " << info.data.dimension() 
                  << "D -> " << pca_dims << "D\n";
        info.data = preprocessing::apply_pca(info.data, pca_dims);
    }
    
    std::cout << "Preprocessing completed for dataset " << name << "\n";
}

Dataset DatasetManager::create_subset(const std::string& name, size_t start_idx, size_t count) const {
    const auto& dataset = get_dataset(name);
    
    if (start_idx >= dataset.size()) {
        throw std::runtime_error("Start index out of bounds");
    }
    
    size_t end_idx = std::min(start_idx + count, dataset.size());
    Dataset subset;
    
    for (size_t i = start_idx; i < end_idx; ++i) {
        subset.add_vector(dataset[i]);
    }
    
    return subset;
}

void DatasetManager::generate_synthetic_dataset(const std::string& name, size_t num_vectors,
                                              size_t dimension, const std::string& distribution,
                                              uint32_t seed) {
    std::cout << "Generating synthetic dataset " << name << ": " 
              << num_vectors << " vectors, " << dimension << "D, " 
              << distribution << " distribution\n";
    
    auto dataset = utils::generate_synthetic_dataset(num_vectors, dimension, distribution, seed);
    
    DatasetInfo info;
    info.name = name;
    info.path = "synthetic://" + name;
    info.format = "synthetic";
    info.loaded = true;
    info.data = std::move(dataset);
    
    datasets_[name] = std::move(info);
    
    std::cout << "Generated synthetic dataset " << name << "\n";
}

DatasetManager::DatasetStats DatasetManager::get_dataset_stats(const std::string& name) const {
    const auto& info = get_dataset_info(name);
    
    DatasetStats stats;
    stats.name = name;
    stats.file_path = info.path;
    stats.format = info.format;
    
    if (info.loaded) {
        stats.num_vectors = info.data.size();
        stats.dimension = info.data.dimension();
        
        // Calculate mean norm
        double total_norm = 0.0;
        std::vector<double> norms;
        norms.reserve(info.data.size());
        
        for (const auto& vector : info.data) {
            double norm = 0.0;
            for (float val : vector.data()) {
                norm += val * val;
            }
            norm = std::sqrt(norm);
            norms.push_back(norm);
            total_norm += norm;
        }
        
        stats.mean_norm = total_norm / info.data.size();
        
        // Calculate std of norms
        double variance = 0.0;
        for (double norm : norms) {
            variance += (norm - stats.mean_norm) * (norm - stats.mean_norm);
        }
        stats.std_norm = std::sqrt(variance / info.data.size());
        
        // Estimate memory usage
        stats.memory_usage_bytes = info.data.size() * info.data.dimension() * sizeof(float);
    } else {
        stats.num_vectors = 0;
        stats.dimension = 0;
        stats.mean_norm = 0.0;
        stats.std_norm = 0.0;
        stats.memory_usage_bytes = 0;
    }
    
    return stats;
}

void DatasetManager::register_ground_truth(const std::string& dataset_name, 
                                          const std::string& gt_path) {
    validate_dataset_name(dataset_name);
    
    auto& info = get_dataset_info(dataset_name);
    info.ground_truth_path = gt_path;
    
    std::cout << "Registered ground truth for " << dataset_name << ": " << gt_path << "\n";
}

std::vector<std::vector<size_t>> DatasetManager::get_ground_truth(const std::string& dataset_name) const {
    const auto& info = get_dataset_info(dataset_name);
    
    if (info.ground_truth_path.empty()) {
        throw std::runtime_error("No ground truth registered for dataset " + dataset_name);
    }
    
    return utils::load_ground_truth(info.ground_truth_path);
}

void DatasetManager::register_query_set(const std::string& dataset_name,
                                       const std::string& query_path) {
    validate_dataset_name(dataset_name);
    
    auto& info = get_dataset_info(dataset_name);
    
    std::cout << "Loading query set for " << dataset_name << " from " << query_path << "\n";
    
    try {
        info.query_set = utils::load_dataset(query_path);
        info.has_queries = true;
        
        std::cout << "Loaded " << info.query_set.size() << " query vectors for " << dataset_name << "\n";
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to load query set for " + dataset_name + ": " + e.what());
    }
}

const Dataset& DatasetManager::get_query_set(const std::string& dataset_name) const {
    const auto& info = get_dataset_info(dataset_name);
    
    if (!info.has_queries) {
        throw std::runtime_error("No query set registered for dataset " + dataset_name);
    }
    
    return info.query_set;
}

void DatasetManager::validate_dataset_name(const std::string& name) const {
    if (datasets_.find(name) == datasets_.end()) {
        throw std::runtime_error("Dataset not found: " + name);
    }
}

DatasetManager::DatasetInfo& DatasetManager::get_dataset_info(const std::string& name) {
    auto it = datasets_.find(name);
    if (it == datasets_.end()) {
        throw std::runtime_error("Dataset not found: " + name);
    }
    return it->second;
}

const DatasetManager::DatasetInfo& DatasetManager::get_dataset_info(const std::string& name) const {
    auto it = datasets_.find(name);
    if (it == datasets_.end()) {
        throw std::runtime_error("Dataset not found: " + name);
    }
    return it->second;
}

// Preprocessing functions
namespace preprocessing {

void normalize_dataset(Dataset& dataset) {
    for (size_t i = 0; i < dataset.size(); ++i) {
        auto& vector = dataset[i];
        auto& data = vector.data();
        
        // Calculate norm
        double norm = 0.0;
        for (float val : data) {
            norm += val * val;
        }
        norm = std::sqrt(norm);
        
        // Normalize if norm is not zero
        if (norm > 1e-8) {
            for (float& val : data) {
                val = static_cast<float>(val / norm);
            }
        }
    }
}

void center_dataset(Dataset& dataset) {
    if (dataset.empty()) return;
    
    size_t dimension = dataset.dimension();
    std::vector<double> mean(dimension, 0.0);
    
    // Calculate mean
    for (const auto& vector : dataset) {
        for (size_t i = 0; i < dimension; ++i) {
            mean[i] += vector.data()[i];
        }
    }
    
    for (double& m : mean) {
        m /= dataset.size();
    }
    
    // Subtract mean
    for (size_t i = 0; i < dataset.size(); ++i) {
        auto& vector = dataset[i];
        auto& data = vector.data();
        
        for (size_t j = 0; j < dimension; ++j) {
            data[j] -= static_cast<float>(mean[j]);
        }
    }
}

Dataset apply_pca(const Dataset& dataset, size_t target_dimension) {
    if (dataset.empty() || target_dimension >= dataset.dimension()) {
        return dataset; // No reduction needed
    }
    
    // This is a simplified PCA implementation
    // For production use, consider using a proper linear algebra library
    
    size_t n = dataset.size();
    size_t d = dataset.dimension();
    
    // Calculate covariance matrix (simplified approach)
    // In practice, you'd want to use proper SVD/eigendecomposition
    
    Dataset reduced_dataset;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    // Generate random projection matrix (as PCA approximation)
    std::vector<std::vector<float>> projection(target_dimension, std::vector<float>(d));
    for (size_t i = 0; i < target_dimension; ++i) {
        for (size_t j = 0; j < d; ++j) {
            projection[i][j] = dist(rng) / std::sqrt(static_cast<float>(d));
        }
    }
    
    // Apply projection
    for (const auto& vector : dataset) {
        std::vector<float> reduced_data(target_dimension);
        
        for (size_t i = 0; i < target_dimension; ++i) {
            float dot_product = 0.0f;
            for (size_t j = 0; j < d; ++j) {
                dot_product += projection[i][j] * vector.data()[j];
            }
            reduced_data[i] = dot_product;
        }
        
        reduced_dataset.add_vector(Vector(std::move(reduced_data)));
    }
    
    return reduced_dataset;
}

DatasetStatistics calculate_statistics(const Dataset& dataset) {
    DatasetStatistics stats;
    
    if (dataset.empty()) return stats;
    
    size_t n = dataset.size();
    size_t d = dataset.dimension();
    
    stats.mean.resize(d, 0.0);
    stats.std_dev.resize(d, 0.0);
    
    // Calculate mean
    for (const auto& vector : dataset) {
        for (size_t i = 0; i < d; ++i) {
            stats.mean[i] += vector.data()[i];
        }
    }
    
    for (double& m : stats.mean) {
        m /= n;
    }
    
    // Calculate standard deviation
    for (const auto& vector : dataset) {
        for (size_t i = 0; i < d; ++i) {
            double diff = vector.data()[i] - stats.mean[i];
            stats.std_dev[i] += diff * diff;
        }
    }
    
    for (double& s : stats.std_dev) {
        s = std::sqrt(s / n);
    }
    
    // Calculate norm statistics
    double total_norm = 0.0;
    std::vector<double> norms;
    norms.reserve(n);
    
    for (const auto& vector : dataset) {
        double norm = 0.0;
        for (float val : vector.data()) {
            norm += val * val;
        }
        norm = std::sqrt(norm);
        norms.push_back(norm);
        total_norm += norm;
    }
    
    stats.mean_norm = total_norm / n;
    
    double norm_variance = 0.0;
    for (double norm : norms) {
        norm_variance += (norm - stats.mean_norm) * (norm - stats.mean_norm);
    }
    stats.std_norm = std::sqrt(norm_variance / n);
    
    // Estimate intrinsic dimension (simplified)
    stats.intrinsic_dimension = estimate_intrinsic_dimension(dataset);
    
    return stats;
}

size_t estimate_intrinsic_dimension(const Dataset& dataset, size_t sample_size) {
    if (dataset.empty()) return 0;
    
    // Simplified intrinsic dimension estimation using correlation dimension
    // This is a basic approximation - for research, use more sophisticated methods
    
    size_t n = std::min(sample_size, dataset.size());
    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> dist(0, dataset.size() - 1);
    
    std::vector<size_t> sample_indices;
    for (size_t i = 0; i < n; ++i) {
        sample_indices.push_back(dist(rng));
    }
    
    // Calculate pairwise distances
    std::vector<double> distances;
    for (size_t i = 0; i < sample_indices.size(); ++i) {
        for (size_t j = i + 1; j < sample_indices.size(); ++j) {
            const auto& v1 = dataset[sample_indices[i]];
            const auto& v2 = dataset[sample_indices[j]];
            
            double dist_sq = 0.0;
            for (size_t k = 0; k < v1.dimension(); ++k) {
                double diff = v1.data()[k] - v2.data()[k];
                dist_sq += diff * diff;
            }
            distances.push_back(std::sqrt(dist_sq));
        }
    }
    
    if (distances.empty()) return dataset.dimension();
    
    std::sort(distances.begin(), distances.end());
    
    // Use median distance as characteristic scale
    double median_distance = distances[distances.size() / 2];
    
    // Count neighbors within median distance
    size_t neighbors_within_median = 0;
    for (double d : distances) {
        if (d <= median_distance) {
            neighbors_within_median++;
        }
    }
    
    // Rough estimate based on neighbor count
    // This is a very simplified approximation
    double density_ratio = static_cast<double>(neighbors_within_median) / distances.size();
    size_t estimated_dim = static_cast<size_t>(-std::log(density_ratio) / std::log(2.0));
    
    return std::min(estimated_dim, dataset.dimension());
}

} // namespace preprocessing
} // namespace vub