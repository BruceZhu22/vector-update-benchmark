#pragma once

#include "vector_index_adapter.hpp"
// Include Greator headers - Greator is based on FreshDiskANN with topology-aware updates
#include "../../algorithms/Greator/include/index.h"
#include "../../algorithms/Greator/include/parameters.h"
#include "../../algorithms/Greator/include/utils.h"

namespace vub {

/**
 * @brief Greator adapter implementing the VectorIndexAdapter interface
 * 
 * Greator introduces a topology-aware local update strategy:
 *   - Deletes are lazy-marked with NO consolidation and NO compact_data
 *   - Graph quality is maintained through approximate in-neighbor estimation
 *     during insert (local topology repair), not global graph repair
 *   - This avoids the expensive consolidate_deletes()+compact_data() entirely
 *   - Result: fastest delete throughput, with local repair maintaining recall
 *
 * Key differences from baselines:
 *   - vs IP-DiskANN: No consolidation on delete (IP does consolidate+compact immediately)
 *   - vs LM-DiskANN: No deferred consolidation either (LM accumulates then consolidates)
 *   - R=48 (lower than baselines' R=64) since topology-aware insert maintains quality
 *   - Separated build_L (200) / search_L (tuned) for independent control
 */
class GreatorAdapter : public VectorIndexAdapter {
public:
    GreatorAdapter();
    ~GreatorAdapter() override;
    
    // Basic interface
    std::string get_algorithm_name() const override { return "Greator"; }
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
    
    // Greator specific: Set ef_search for recall tuning
    void set_ef_search(size_t ef) override { search_L_ = ef; }
    
    // Distance computation tracking
    long get_distance_computations() const;
    void reset_distance_computations();
    
private:
    // Greator index (uses diskann namespace internally)
    std::unique_ptr<diskann::Index<float, uint32_t>> index_;
    
    // Configuration parameters
    size_t dimension_;
    size_t max_points_;
    size_t build_L_;            // Build-time search list size (like ef_construction)
    size_t search_L_;           // Search-time search list size (like ef_search)
    size_t max_degree_;         // Maximum degree of nodes in graph (R)
    float alpha_;               // Graph density parameter
    bool enable_tags_;          // Enable tags for dynamic indexing
    bool support_eager_delete_; // Support immediate delete with graph repair
    size_t num_threads_;        // Number of threads for operations
    std::string metric_type_ = "L2";  // Distance metric: "L2" or "IP"
    bool tight_alloc_ = false;
    
    // Greator-specific parameters
    bool use_topo_;             // Use topology-aware update strategy (Greator's key feature)
    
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
    
    // Pre-allocated scratch buffers for fast search (avoid per-search heap alloc)
    std::vector<unsigned> scratch_indices_;
    std::vector<float> scratch_distances_;
    size_t scratch_L_ = 0;  // Current scratch buffer size
    
    // Helper methods
    void initialize_index();
    void ensure_scratch_buffers(size_t L);
    void update_metrics_after_operation(double operation_time_ms, UpdateType type);
    std::vector<float> vector_to_format(const Vector& vec);
};

} // namespace vub






