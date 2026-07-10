#pragma once

#include "vector_index_adapter.hpp"
#include <memory>

// We need to use a different namespace to avoid conflicts with the main hnswlib
// The MN-RU hnswlib_method7 implementation is included only in the .cpp file
// and wrapped in a separate namespace

// Forward declarations for MN-RU internal types
namespace mnru_internal {
    class L2Space;
    template<typename dist_t> class HierarchicalNSW;
}

namespace vub {

/**
 * @brief MN-RU (Multi-Node Routing Update) adapter implementing the VectorIndexAdapter interface
 * 
 * This adapter wraps the MN-RU algorithm which is based on HNSW with improved
 * update operations using the updatePoint and repairConnectionsForUpdate methods.
 */
class MNRUAdapter : public VectorIndexAdapter {
public:
    MNRUAdapter();
    ~MNRUAdapter() override;
    
    // Prevent copying (because of unique_ptr members)
    MNRUAdapter(const MNRUAdapter&) = delete;
    MNRUAdapter& operator=(const MNRUAdapter&) = delete;
    
    // Basic interface
    std::string get_algorithm_name() const override { return "MN-RU"; }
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
    void batch_delete(const std::vector<size_t>& ids);
    
    // Batch operations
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
    
    // Capability flags
    bool supports_insert() const override { return true; }
    bool supports_update() const override { return true; }
    bool supports_delete() const override { return true; }
    bool supports_batch_operations() const override { return true; }
    
    // Distance computation tracking
    long get_distance_computations() const;
    void reset_distance_computations();

private:
    // HNSW index using MN-RU method7 implementation
    // Using void* to hide implementation details and avoid namespace conflicts
    void* space_ptr_ = nullptr;
    void* index_ptr_ = nullptr;
    
    // Index state
    bool index_built_ = false;
    
    // Configuration parameters
    size_t dimension_ = 0;
    size_t max_elements_ = 100000;
    size_t M_ = 16;              // Max connections per node
    size_t ef_construction_ = 200; // Size of dynamic candidate list during construction
    size_t ef_search_ = 50;      // Size of dynamic candidate list during search
    std::string metric_type_ = "L2";  // Distance metric: "L2" or "IP" (inner product/MIPS)
    bool tight_alloc_ = false;        // If true, don't auto-expand max_elements
    
    // Metrics tracking
    UpdateMetrics metrics_{};
    size_t current_count_ = 0;
    
    // Performance counters
    size_t insert_count_ = 0;
    size_t update_count_ = 0;
    size_t delete_count_ = 0;
    double total_insert_time_ms_ = 0.0;
    double total_update_time_ms_ = 0.0;
    double total_delete_time_ms_ = 0.0;
};

} // namespace vub
