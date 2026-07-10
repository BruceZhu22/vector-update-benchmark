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
 * LM-DiskANN (Lazy Merge DiskANN) uses a lazy merge strategy:
 *   - Deletes are lazy-marked with NO immediate graph repair
 *   - Consolidation (consolidate_deletes + compact_data) is deferred
 *     until the number of pending deletes exceeds a configurable threshold
 *   - This amortizes the expensive graph repair cost across many operations
 *   - Trade-off: recall may degrade slightly before consolidation
 *
 * Key parameters:
 *   - merge_threshold: Number of accumulated lazy deletes before consolidation (default 1000)
 *   - build_L: Build-time search list size (separate from search_L)
 *   - search_L: Query-time search list size (tuned by benchmark)
 *   - R: Max out-degree, default 64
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
    
    // Set ef_search - maps to search_L_ (separate from build_L_)
    void set_ef_search(size_t ef) override { search_L_ = ef; }
    
    // Distance computation tracking
    long get_distance_computations() const;
    void reset_distance_computations();
    
private:
    // LM-DiskANN index
    std::unique_ptr<diskann::Index<float, uint32_t>> index_;
    
    // Configuration parameters - separated build/search L
    size_t dimension_;
    size_t max_points_;
    size_t build_L_;             // Build-time search list size (aligned with ef_construction)
    size_t search_L_;            // Query-time search list size (tuned by benchmark)
    size_t max_degree_;          // Maximum out-degree (R) - 64 for in-place robustness
    float alpha_;                // Pruning parameter
    bool enable_tags_;
    bool support_eager_delete_;
    size_t num_threads_;
    std::string metric_type_ = "L2";
    bool tight_alloc_ = false;
    
    // *** LM-DiskANN specific: lazy merge threshold ***
    size_t merge_threshold_;     // Consolidate after this many pending deletes
    size_t pending_deletes_;     // Current count of lazy-deleted but unconsolidated entries
    
    // Scratch buffers for fast search (avoid per-query allocation)
    std::vector<uint32_t> scratch_indices_;
    std::vector<float> scratch_distances_;
    size_t scratch_L_ = 0;
    
    void ensure_scratch_buffers(size_t L);
    
    // Consolidation helper - called when pending_deletes_ >= merge_threshold_
    void maybe_consolidate();
    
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
