#pragma once

#include "vector_index_adapter.hpp"
#include <memory>

namespace vub {

// Forward declaration
class WolverineAdapterImpl;

/**
 * @brief Wolverine adapter implementing the VectorIndexAdapter interface
 * 
 * This adapter directly uses the Wolverine HNSW implementation
 * with patchDelete for graph repair during deletions.
 */
class WolverineAdapter : public VectorIndexAdapter {
public:
    WolverineAdapter();
    ~WolverineAdapter() override;
    
    // Basic interface
    std::string get_algorithm_name() const override { return "Wolverine"; }
    std::string get_algorithm_version() const override { return "1.0"; }
    
    void set_parameters(const std::unordered_map<std::string, std::string>& params) override;
    
    // Index operations  
    void build_index(const Dataset& dataset) override;
    void load_index(const std::string& filename) override;
    void save_index(const std::string& filename) override;
    
    // Vector operations
    void insert_vector(const Vector& vector, size_t id) override;
    void update_vector(size_t id, const Vector& new_vector) override;
    void delete_vector(size_t id) override;
    
    // Batch operations
    void batch_delete(const std::vector<size_t>& ids);
    void batch_update(const std::vector<UpdateOperation>& operations) override;
    
    // Search operations
    SearchResult search(const Vector& query, size_t k) override;
    std::vector<SearchResult> batch_search(const std::vector<Vector>& queries, size_t k) override;
    
    // Metrics and introspection
    UpdateMetrics get_metrics() override;
    void reset_metrics() override;
    
    // Memory and size information
    size_t get_memory_usage() const override;
    size_t get_index_size() const override;
    
    // Degree statistics
    DegreeStats get_degree_stats() const override;
    
    // Recall tuning
    void set_ef_search(size_t ef) override;
    
    // Distance computation tracking
    long get_distance_computations() const;
    void reset_distance_computations();

private:
    std::unique_ptr<WolverineAdapterImpl> impl_;
    
    // Index state
    bool index_built_ = false;
    
    // Configuration
    size_t dimension_ = 0;
    size_t max_elements_ = 100000;
    std::string metric_type_ = "L2";
    bool tight_alloc_ = false;
    
    // Metrics
    UpdateMetrics metrics_{};
    
    // Counters for average calculation
    size_t insert_count_ = 0;
    size_t update_count_ = 0;
    size_t delete_count_ = 0;
    double total_insert_time_ms_ = 0.0;
    double total_update_time_ms_ = 0.0;
    double total_delete_time_ms_ = 0.0;
};

} // namespace vub