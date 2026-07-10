#pragma once

#include "vector_index_adapter.hpp"
// Include IP-DiskANN headers (baseline from Greator)
#include "../../algorithms/Greator/baseline/IP-DiskANN/include/index.h"
#include "../../algorithms/Greator/baseline/IP-DiskANN/include/parameters.h"
#include "../../algorithms/Greator/baseline/IP-DiskANN/include/utils.h"

namespace vub {

/**
 * @brief IP-DiskANN adapter implementing the VectorIndexAdapter interface
 * 
 * IP-DiskANN (In-Place DiskANN) uses in-place update strategy:
 *   - After batch delete, performs full consolidation + data compaction
 *   - consolidate() = consolidate_deletes() + compact_data()
 *   - Higher R (64) for robustness against in-place graph repair
 *   - Designed for sliding-window / expiration-based update patterns
 *   - Supports large-scale datasets (10M+ vectors)
 */
class IPDiskANNAdapter : public VectorIndexAdapter {
public:
    IPDiskANNAdapter();
    ~IPDiskANNAdapter() override;
    
    // Basic interface
    std::string get_algorithm_name() const override { return "IP-DiskANN"; }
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
    
    // Graph degree stats
    DegreeStats get_degree_stats() const override;
    
    // Capabilities
    bool supports_insert() const override { return true; }
    bool supports_update() const override { return true; }
    bool supports_delete() const override { return true; }
    bool supports_batch_operations() const override { return true; }
    
    // Set ef_search for recall tuning (separate from build_L)
    void set_ef_search(size_t ef) override { search_L_ = ef; }
    
    // Distance computation tracking
    long get_distance_computations() const;
    void reset_distance_computations();
    
private:
    // IP-DiskANN index (uses diskann namespace internally)
    std::unique_ptr<diskann::Index<float, uint32_t>> index_;
    
    // Configuration parameters
    size_t dimension_;
    size_t max_points_;
    size_t build_L_;            // Build-time search list size (like ef_construction)
    size_t search_L_;           // Search-time search list size (like ef_search)  
    size_t max_degree_;         // Maximum degree R (IP-DiskANN uses higher R=64)
    float alpha_;               // Graph density parameter
    bool enable_tags_;          // Enable tags for dynamic indexing
    bool support_eager_delete_; // Support immediate delete with graph repair
    size_t num_threads_;        // Number of threads for operations
    std::string metric_type_ = "L2";  // Distance metric
    bool tight_alloc_ = false;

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
    
    // Pre-allocated scratch buffers for fast search
    std::vector<unsigned> scratch_indices_;
    std::vector<float> scratch_distances_;
    size_t scratch_L_ = 0;
    
    // Helper methods
    void initialize_index();
    void ensure_scratch_buffers(size_t L);
    void update_metrics_after_operation(double operation_time_ms, UpdateType type);
    std::vector<float> vector_to_format(const Vector& vec);
};

} // namespace vub
