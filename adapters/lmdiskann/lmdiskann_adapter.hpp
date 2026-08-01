#pragma once

#include "vector_index_adapter.hpp"
// Include LM-DiskANN headers (baseline from Greator - Lazy Merge DiskANN)
#include "../../algorithms/Greator/baseline/LM-DiskANN/include/index.h"
#include "../../algorithms/Greator/baseline/LM-DiskANN/include/parameters.h"
#include "../../algorithms/Greator/baseline/LM-DiskANN/include/utils.h"

namespace vub {

/**
 * @brief LM-DiskANN adapter implementing the VectorIndexAdapter interface
 * 
 * LM-DiskANN (Lazy Merge DiskANN) is a baseline algorithm from Greator paper.
 * Uses lazy merge strategy for handling deleted vectors.
 */
class LMDiskANNAdapter : public VectorIndexAdapter {
public:
    LMDiskANNAdapter();
    ~LMDiskANNAdapter() override;
    
    // Basic interface
    std::string get_algorithm_name() const override { return "LM-DiskANN"; }
    std::string get_algorithm_version() const override { return "1.0"; }
    
    void set_parameters(const std::unordered_map<std::string, std::string>& params) override;
    
    // Index management
    void build_index(const Dataset& dataset) override;
    void load_index(const std::string& filename) override;
    void save_index(const std::string& filename) override;
    void prepare_load(size_t dimension);  // allocate empty index shell before load_index

    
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
    bool supports_batch_operations() const override { return true; }
    
    // Set ef_search for recall tuning
    void set_ef_search(size_t ef) override { search_L_ = ef; }
    
    // Distance computation tracking
    long get_distance_computations() const;
    void reset_distance_computations();
    
private:
    // LM-DiskANN index (uses diskann namespace internally)
    std::unique_ptr<diskann::Index<float, uint32_t>> index_;
    
    // Configuration parameters
    size_t dimension_;
    size_t max_points_;
    size_t build_L_;            // Construction / insert / consolidate L
    size_t search_L_;           // Search L (tuned via set_ef_search)
    size_t max_degree_;         // Maximum degree of nodes in graph (R)
    float alpha_;               // Graph density parameter
    bool enable_tags_;          // Enable tags for dynamic indexing
    bool support_eager_delete_; // Support immediate delete with graph repair
    size_t num_threads_;        // Number of threads for operations
    std::string metric_type_ = "L2";  // Distance metric: "L2" or "IP"
    
    // Metrics tracking
    UpdateMetrics metrics_;
    std::chrono::high_resolution_clock::time_point start_time_;
    size_t operation_count_;
    
    // Performance tracking
    uint64_t insert_count_ = 0;
    uint64_t update_count_ = 0;
    uint64_t delete_count_ = 0;
    double total_insert_time_ms_ = 0.0;
    double total_update_time_ms_ = 0.0;
    double total_delete_time_ms_ = 0.0;
    
    // Helper methods
    void initialize_index();
    void update_metrics_after_operation(double operation_time_ms, UpdateType type);
    std::vector<float> vector_to_format(const Vector& vec);
};

} // namespace vub




