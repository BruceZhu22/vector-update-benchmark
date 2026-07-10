#include "benchmark_framework.hpp"
#include <fstream>
#include <iostream>
#include <cstring>
#include <filesystem>
#include <algorithm>
#include <random>
#include <unordered_set>
#include <sys/stat.h>
#include <unistd.h>
#include <sys/resource.h>

namespace vub {
namespace utils {

Dataset load_dataset(const std::string& filename) {
    Dataset dataset;
    
    // Determine file format from extension
    std::string ext = std::filesystem::path(filename).extension();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    
    if (ext == ".fvecs") {
        load_fvecs_dataset(filename, dataset);
    } else if (ext == ".bvecs") {
        load_bvecs_dataset(filename, dataset);
    } else if (ext == ".bin") {
        load_binary_dataset(filename, dataset);
    } else if (ext == ".txt" || ext == ".csv") {
        load_text_dataset(filename, dataset);
    } else {
        throw std::runtime_error("Unsupported dataset format: " + ext);
    }
    
    if (dataset.empty()) {
        throw std::runtime_error("Loaded dataset is empty");
    }
    
    std::cout << "Loaded dataset: " << dataset.size() << " vectors, " 
              << dataset.dimension() << "D\n";
    
    return dataset;
}

void load_fvecs_dataset(const std::string& filename, Dataset& dataset) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    // Read first vector to get dimension
    int32_t dim;
    file.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
    if (file.fail()) {
        throw std::runtime_error("Failed to read dimension from fvecs file");
    }
    
    // Reset to beginning
    file.seekg(0, std::ios::beg);
    
    std::vector<float> buffer(dim);
    
    while (file.good()) {
        // Read dimension
        int32_t current_dim;
        file.read(reinterpret_cast<char*>(&current_dim), sizeof(int32_t));
        if (file.eof()) break;
        
        if (current_dim != dim) {
            throw std::runtime_error("Inconsistent dimension in fvecs file");
        }
        
        // Read vector data
        file.read(reinterpret_cast<char*>(buffer.data()), dim * sizeof(float));
        if (file.fail()) {
            throw std::runtime_error("Failed to read vector data from fvecs file");
        }
        
        dataset.add_vector(Vector(buffer));
    }
    
    file.close();
}

void load_bvecs_dataset(const std::string& filename, Dataset& dataset) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    // Read first vector to get dimension
    int32_t dim;
    file.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
    if (file.fail()) {
        throw std::runtime_error("Failed to read dimension from bvecs file");
    }
    
    // Reset to beginning
    file.seekg(0, std::ios::beg);
    
    std::vector<uint8_t> byte_buffer(dim);
    std::vector<float> float_buffer(dim);
    
    while (file.good()) {
        // Read dimension
        int32_t current_dim;
        file.read(reinterpret_cast<char*>(&current_dim), sizeof(int32_t));
        if (file.eof()) break;
        
        if (current_dim != dim) {
            throw std::runtime_error("Inconsistent dimension in bvecs file");
        }
        
        // Read vector data as bytes
        file.read(reinterpret_cast<char*>(byte_buffer.data()), dim);
        if (file.fail()) {
            throw std::runtime_error("Failed to read vector data from bvecs file");
        }
        
        // Convert bytes to floats
        for (int32_t i = 0; i < dim; ++i) {
            float_buffer[i] = static_cast<float>(byte_buffer[i]);
        }
        
        dataset.add_vector(Vector(float_buffer));
    }
    
    file.close();
}

void load_binary_dataset(const std::string& filename, Dataset& dataset) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    // Read header: num_vectors, dimension
    uint32_t num_vectors, dimension;
    file.read(reinterpret_cast<char*>(&num_vectors), sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(&dimension), sizeof(uint32_t));
    
    if (file.fail()) {
        throw std::runtime_error("Failed to read header from binary file");
    }
    
    std::vector<float> buffer(dimension);
    
    for (uint32_t i = 0; i < num_vectors; ++i) {
        file.read(reinterpret_cast<char*>(buffer.data()), dimension * sizeof(float));
        if (file.fail()) {
            throw std::runtime_error("Failed to read vector " + std::to_string(i) + " from binary file");
        }
        
        dataset.add_vector(Vector(buffer));
    }
    
    file.close();
}

void load_text_dataset(const std::string& filename, Dataset& dataset) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue; // Skip empty lines and comments
        
        std::istringstream iss(line);
        std::vector<float> values;
        float value;
        
        while (iss >> value) {
            values.push_back(value);
        }
        
        if (!values.empty()) {
            dataset.add_vector(Vector(std::move(values)));
        }
    }
    
    file.close();
}

void save_dataset(const Dataset& dataset, const std::string& filename) {
    std::string ext = std::filesystem::path(filename).extension();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    
    if (ext == ".bin") {
        save_binary_dataset(dataset, filename);
    } else if (ext == ".txt") {
        save_text_dataset(dataset, filename);
    } else {
        throw std::runtime_error("Unsupported output format: " + ext);
    }
}

void save_binary_dataset(const Dataset& dataset, const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot create file: " + filename);
    }
    
    // Write header
    uint32_t num_vectors = static_cast<uint32_t>(dataset.size());
    uint32_t dimension = static_cast<uint32_t>(dataset.dimension());
    
    file.write(reinterpret_cast<const char*>(&num_vectors), sizeof(uint32_t));
    file.write(reinterpret_cast<const char*>(&dimension), sizeof(uint32_t));
    
    // Write vectors
    for (const auto& vector : dataset) {
        file.write(reinterpret_cast<const char*>(vector.raw_data()), 
                   dimension * sizeof(float));
    }
    
    file.close();
}

void save_text_dataset(const Dataset& dataset, const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot create file: " + filename);
    }
    
    for (const auto& vector : dataset) {
        for (size_t i = 0; i < vector.dimension(); ++i) {
            if (i > 0) file << " ";
            file << vector.data()[i];
        }
        file << "\n";
    }
    
    file.close();
}

std::vector<std::vector<size_t>> load_ground_truth(const std::string& filename) {
    std::vector<std::vector<size_t>> ground_truth;
    
    std::string ext = std::filesystem::path(filename).extension();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    
    if (ext == ".ivecs") {
        load_ivecs_ground_truth(filename, ground_truth);
    } else if (ext == ".txt") {
        load_text_ground_truth(filename, ground_truth);
    } else {
        throw std::runtime_error("Unsupported ground truth format: " + ext);
    }
    
    return ground_truth;
}

void load_ivecs_ground_truth(const std::string& filename, std::vector<std::vector<size_t>>& ground_truth) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open ground truth file: " + filename);
    }
    
    while (file.good()) {
        // Read dimension (k)
        int32_t k;
        file.read(reinterpret_cast<char*>(&k), sizeof(int32_t));
        if (file.eof()) break;
        
        // Read k nearest neighbor IDs
        std::vector<int32_t> neighbors(k);
        file.read(reinterpret_cast<char*>(neighbors.data()), k * sizeof(int32_t));
        if (file.fail()) {
            throw std::runtime_error("Failed to read ground truth data");
        }
        
        // Convert to size_t
        std::vector<size_t> gt_row;
        gt_row.reserve(k);
        for (int32_t id : neighbors) {
            gt_row.push_back(static_cast<size_t>(id));
        }
        
        ground_truth.push_back(std::move(gt_row));
    }
    
    file.close();
}

void load_text_ground_truth(const std::string& filename, std::vector<std::vector<size_t>>& ground_truth) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open ground truth file: " + filename);
    }
    
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        
        std::istringstream iss(line);
        std::vector<size_t> neighbors;
        size_t id;
        
        while (iss >> id) {
            neighbors.push_back(id);
        }
        
        if (!neighbors.empty()) {
            ground_truth.push_back(std::move(neighbors));
        }
    }
    
    file.close();
}

double calculate_recall(const std::vector<size_t>& predicted,
                       const std::vector<size_t>& ground_truth,
                       size_t k) {
    if (predicted.empty() || ground_truth.empty()) {
        return 0.0;
    }
    
    size_t effective_k = std::min({k, predicted.size(), ground_truth.size()});
    
    // Count how many of the first k predicted neighbors are in ground truth
    size_t matches = 0;
    std::unordered_set<size_t> gt_set(ground_truth.begin(), 
                                      ground_truth.begin() + effective_k);
    
    for (size_t i = 0; i < effective_k; ++i) {
        if (gt_set.find(predicted[i]) != gt_set.end()) {
            matches++;
        }
    }
    
    return static_cast<double>(matches) / effective_k;
}

size_t get_memory_usage() {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        return static_cast<size_t>(usage.ru_maxrss * 1024); // Convert KB to bytes
    }
    return 0;
}

size_t get_file_size(const std::string& filename) {
    try {
        return std::filesystem::file_size(filename);
    } catch (const std::filesystem::filesystem_error&) {
        return 0;
    }
}

void create_directory(const std::string& path) {
    try {
        std::filesystem::create_directories(path);
    } catch (const std::filesystem::filesystem_error& e) {
        throw std::runtime_error("Failed to create directory " + path + ": " + e.what());
    }
}

std::string get_timestamp() {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    
    std::stringstream ss;
    ss << std::put_time(std::localtime(&time_t), "%Y%m%d_%H%M%S");
    return ss.str();
}

Dataset generate_synthetic_dataset(size_t num_vectors, size_t dimension, 
                                 const std::string& distribution, 
                                 uint32_t seed) {
    Dataset dataset;
    std::mt19937 rng(seed);
    
    if (distribution == "gaussian" || distribution == "normal") {
        std::normal_distribution<float> dist(0.0f, 1.0f);
        
        for (size_t i = 0; i < num_vectors; ++i) {
            std::vector<float> vector_data(dimension);
            for (size_t j = 0; j < dimension; ++j) {
                vector_data[j] = dist(rng);
            }
            dataset.add_vector(Vector(std::move(vector_data)));
        }
    } else if (distribution == "uniform") {
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        
        for (size_t i = 0; i < num_vectors; ++i) {
            std::vector<float> vector_data(dimension);
            for (size_t j = 0; j < dimension; ++j) {
                vector_data[j] = dist(rng);
            }
            dataset.add_vector(Vector(std::move(vector_data)));
        }
    } else if (distribution == "clustered") {
        // Generate clustered data with 10 clusters by default
        size_t num_clusters = 10;
        std::uniform_int_distribution<size_t> cluster_dist(0, num_clusters - 1);
        std::normal_distribution<float> cluster_center_dist(0.0f, 3.0f);
        std::normal_distribution<float> point_dist(0.0f, 0.5f);
        
        // Generate cluster centers
        std::vector<std::vector<float>> centers(num_clusters);
        for (size_t c = 0; c < num_clusters; ++c) {
            centers[c].resize(dimension);
            for (size_t j = 0; j < dimension; ++j) {
                centers[c][j] = cluster_center_dist(rng);
            }
        }
        
        // Generate points around clusters
        for (size_t i = 0; i < num_vectors; ++i) {
            size_t cluster_id = cluster_dist(rng);
            std::vector<float> vector_data(dimension);
            
            for (size_t j = 0; j < dimension; ++j) {
                vector_data[j] = centers[cluster_id][j] + point_dist(rng);
            }
            dataset.add_vector(Vector(std::move(vector_data)));
        }
    } else {
        throw std::runtime_error("Unknown distribution: " + distribution);
    }
    
    return dataset;
}

} // namespace utils
} // namespace vub