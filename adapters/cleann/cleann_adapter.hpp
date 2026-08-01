#pragma once

#include "vector_index_adapter.hpp"
#include "../../algorithms/CleANN/include/index.h"
#include "../../algorithms/CleANN/include/parameters.h"
#include "../../algorithms/CleANN/include/utils.h"

namespace vub {

/**
 * @brief CleANN adapter implementing the VectorIndexAdapter interface
 */
class CleANNAdapter : public VectorIndexAdapter {
public:
    CleANNAdapter();
    ~CleANNAdapter() override;
    
    // Basic interface
    std::string get_algorithm_name() const override { return "CleANN"; }
    std::string get_algorithm_version() const override { return "1.0"; }
    
    void set_parameters(const std::unordered_map<std::string, std::string>& params) override;
    
    // Index management
    void build_index(const Dataset& dataset) override;
    void load_index(const std::string& filename) override;
    void save_index(const std::string& filename) override;
    
    // Update operations
    void insert_vector(const Vector& vector, size_t id) override;
    void update_vector(size_t id, const Vector& new_vector) override;
    void delete_vector(size_t id) override;
    void batch_delete(const std::vector<size_t>& ids);
    void batch_update(const std::vector<UpdateOperation>& operations) override;
    
    // Search operations
    SearchResult search(const Vector& query, size_t k) override;
    std::vector<SearchResult> batch_search(const std::vector<Vector>& queries, size_t k) override;
    
    // Metrics and status
    UpdateMetrics get_metrics() override;
    void reset_metrics() override;
    size_t get_memory_usage() const override;
    size_t get_index_size() const override;
    
    // Capabilities
    bool supports_insert() const override { return true; }
    bool supports_update() const override { return true; }
    bool supports_delete() const override { return true; }
    bool supports_batch_operations() const override { return false; }

    // Must not share build/insert L with tuned search L
    void set_ef_search(size_t ef) override { search_L_ = ef; }
    
    // Distance computation tracking
    long get_distance_computations() const;
    void reset_distance_computations();
    
private:
    std::unique_ptr<diskann::Index<float, uint32_t>> index_;
    
    size_t dimension_;
    size_t max_points_;
    size_t build_L_;            // Construction / insert L (fixed)
    size_t search_L_;           // Search L (tuned via set_ef_search)
    size_t max_degree_;         // R
    size_t num_clusters_;
    size_t cluster_size_;
    size_t search_width_;
    size_t num_threads_ = 96;
    bool enable_tags_;
    bool concurrent_updates_;
    bool pq_dist_build_;
    std::string metric_type_ = "L2";
    
    UpdateMetrics metrics_;
    std::chrono::high_resolution_clock::time_point start_time_;
    size_t operation_count_;
    
    uint64_t insert_count_ = 0;
    uint64_t update_count_ = 0;
    uint64_t delete_count_ = 0;
    double total_insert_time_ms_ = 0.0;
    double total_update_time_ms_ = 0.0;
    double total_delete_time_ms_ = 0.0;
    
    void initialize_index();
    void update_metrics_after_operation(double operation_time_ms, UpdateType type);
    std::vector<float> vector_to_cleann_format(const Vector& vec);
};

} // namespace vub
