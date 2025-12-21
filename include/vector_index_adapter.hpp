#pragma once

#include <vector>
#include <string>
#include <memory>
#include <chrono>
#include <unordered_map>
#include <functional>
#include <iostream>
#include <iomanip>

namespace vub {

// Forward declarations
class Vector;
class Dataset;
struct UpdateMetrics;
struct SearchResult;

/**
 * @brief Basic vector representation
 */
class Vector {
public:
    Vector() = default;
    Vector(const std::vector<float>& data);
    Vector(std::vector<float>&& data);
    
    const std::vector<float>& data() const;
    std::vector<float>& data();
    size_t dimension() const;
    
    const float* raw_data() const;
    float* raw_data();
    
private:
    std::vector<float> data_;
};

/**
 * @brief Dataset representation
 */
class Dataset {
public:
    Dataset() = default;
    Dataset(const std::string& filename);
    
    void load_from_file(const std::string& filename);
    void save_to_file(const std::string& filename) const;
    
    void add_vector(const Vector& vec) { vectors_.push_back(vec); }
    void add_vector(Vector&& vec) { vectors_.emplace_back(std::move(vec)); }
    
    const Vector& operator[](size_t idx) const { return vectors_[idx]; }
    Vector& operator[](size_t idx) { return vectors_[idx]; }
    
    size_t size() const { return vectors_.size(); }
    size_t dimension() const { return vectors_.empty() ? 0 : vectors_[0].dimension(); }
    bool empty() const { return vectors_.empty(); }
    
    auto begin() const { return vectors_.begin(); }
    auto end() const { return vectors_.end(); }
    auto begin() { return vectors_.begin(); }
    auto end() { return vectors_.end(); }
    
private:
    std::vector<Vector> vectors_;
};

/**
 * @brief Performance metrics for update operations
 */
struct UpdateMetrics {
    double update_latency_ms = 0.0;     // Average update latency in milliseconds
    double insert_latency_ms = 0.0;     // Average insert latency in milliseconds  
    double delete_latency_ms = 0.0;     // Average delete latency in milliseconds
    double throughput_ops_per_sec = 0.0; // Operations per second
    size_t memory_usage_bytes = 0;       // Current memory usage in bytes
    size_t index_size_bytes = 0;         // Index size on disk in bytes
    double build_time_sec = 0.0;         // Index build time in seconds
    
    // Additional statistics
    std::unordered_map<std::string, double> custom_metrics;
    
    void add_custom_metric(const std::string& name, double value) {
        custom_metrics[name] = value;
    }
};

/**
 * @brief Search result representation
 */
struct SearchResult {
    std::vector<size_t> neighbors;      // Neighbor IDs
    std::vector<float> distances;       // Distances to neighbors
    double search_time_ms = 0.0;        // Search time in milliseconds
    
    SearchResult() = default;
    SearchResult(const std::vector<size_t>& ids, const std::vector<float>& dists)
        : neighbors(ids), distances(dists) {}
};

/**
 * @brief Index degree statistics
 */
struct DegreeStats {
    size_t max_degree = 0;
    double avg_degree = 0.0;
    size_t min_degree = 0;
    size_t count_low_degree = 0;  // count of nodes with degree < 2
    size_t total_nodes = 0;
    
    void print() const {
        std::cout << "Index degree: max:" << max_degree 
                  << "  avg:" << std::fixed << std::setprecision(2) << avg_degree 
                  << "  min:" << min_degree 
                  << "  count(deg<2):" << count_low_degree << std::endl;
    }
};

/**
 * @brief Update operation types
 */
enum class UpdateType {
    INSERT,  // Insert a new vector
    UPDATE,  // Update an existing vector
    DELETE   // Delete an existing vector
};

/**
 * @brief Update operation description
 */
struct UpdateOperation {
    UpdateType type;
    size_t vector_id;
    Vector new_vector;  // Only used for INSERT and UPDATE
    
    UpdateOperation(UpdateType t, size_t id) : type(t), vector_id(id) {}
    UpdateOperation(UpdateType t, size_t id, const Vector& vec) 
        : type(t), vector_id(id), new_vector(vec) {}
};

/**
 * @brief Abstract base class for vector index adapters
 * 
 * This class provides a unified interface for different ANN algorithms.
 * Each algorithm should implement this interface through an adapter class.
 */
class VectorIndexAdapter {
public:
    virtual ~VectorIndexAdapter() = default;
    
    /**
     * @brief Get the name of the algorithm
     */
    virtual std::string get_algorithm_name() const = 0;
    
    /**
     * @brief Get algorithm version
     */
    virtual std::string get_algorithm_version() const = 0;
    
    /**
     * @brief Set algorithm parameters
     */
    virtual void set_parameters(const std::unordered_map<std::string, std::string>& params) = 0;
    
    /**
     * @brief Build index from dataset
     */
    virtual void build_index(const Dataset& dataset) = 0;
    
    /**
     * @brief Load index from file
     */
    virtual void load_index(const std::string& filename) = 0;
    
    /**
     * @brief Save index to file  
     */
    virtual void save_index(const std::string& filename) = 0;
    
    /**
     * @brief Insert a new vector
     */
    virtual void insert_vector(const Vector& vector, size_t id) = 0;
    
    /**
     * @brief Update an existing vector
     */
    virtual void update_vector(size_t id, const Vector& new_vector) = 0;
    
    /**
     * @brief Delete a vector
     */
    virtual void delete_vector(size_t id) = 0;
    
    /**
     * @brief Batch update operations
     */
    virtual void batch_update(const std::vector<UpdateOperation>& operations) = 0;
    
    /**
     * @brief Search for k nearest neighbors
     */
    virtual SearchResult search(const Vector& query, size_t k) = 0;
    
    /**
     * @brief Batch search
     */
    virtual std::vector<SearchResult> batch_search(const std::vector<Vector>& queries, size_t k) = 0;
    
    /**
     * @brief Get current performance metrics
     */
    virtual UpdateMetrics get_metrics() = 0;
    
    /**
     * @brief Reset metrics counters
     */
    virtual void reset_metrics() = 0;
    
    /**
     * @brief Check if algorithm supports specific operation
     */
    virtual bool supports_insert() const { return true; }
    virtual bool supports_update() const { return true; }
    virtual bool supports_delete() const { return true; }
    virtual bool supports_batch_operations() const { return false; }
    
    /**
     * @brief Get memory usage in bytes
     */
    virtual size_t get_memory_usage() const = 0;
    
    /**
     * @brief Get index size in bytes
     */
    virtual size_t get_index_size() const = 0;
    
    /**
     * @brief Get degree statistics for graph-based indices
     */
    virtual DegreeStats get_degree_stats() const { 
        return DegreeStats{}; // Default: empty stats for non-graph indices
    }
    
    /**
     * @brief Set ef_search parameter for recall tuning
     */
    virtual void set_ef_search(size_t ef) {
        // Default: do nothing, only graph-based indices need this
        (void)ef;
    }
    
protected:
    // Helper methods for timing operations
    static double time_operation(const std::function<void()>& operation) {
        auto start = std::chrono::high_resolution_clock::now();
        operation();
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        return duration.count() / 1000.0; // Convert to milliseconds
    }
};

/**
 * @brief Factory for creating algorithm adapters
 */
class AdapterFactory {
public:
    using CreateFunction = std::function<std::unique_ptr<VectorIndexAdapter>()>;
    
    static AdapterFactory& instance();
    void register_adapter(const std::string& name, CreateFunction create_func);
    std::unique_ptr<VectorIndexAdapter> create_adapter(const std::string& name);
    std::vector<std::string> get_available_algorithms() const;
    
private:
    std::unordered_map<std::string, CreateFunction> creators_;
};

/**
 * @brief Helper macro for registering adapters
 */
#define REGISTER_ADAPTER(name, class_name) \
    namespace { \
        struct adapter_registrar_##class_name { \
            adapter_registrar_##class_name() { \
                ::vub::AdapterFactory::instance().register_adapter(name, \
                    []() -> std::unique_ptr<::vub::VectorIndexAdapter> { \
                        return std::make_unique<class_name>(); \
                    }); \
            } \
        }; \
        static adapter_registrar_##class_name registrar_##class_name; \
    }

} // namespace vub