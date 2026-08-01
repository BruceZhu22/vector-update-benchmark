#pragma once

#include "vector_index_adapter.hpp"
#include "../../algorithms/hnswlib/hnswlib/hnswlib.h"
#include <memory>
#include <mutex>
#include <unordered_map>

namespace vub {

/**
 * @brief Adapter for HNSW algorithm using hnswlib library
 */
class HNSWAdapter : public VectorIndexAdapter {
public:
    HNSWAdapter();
    ~HNSWAdapter() = default;

    // VectorIndexAdapter interface
    std::string get_algorithm_name() const override;
    std::string get_algorithm_version() const override;
    void set_parameters(const std::unordered_map<std::string, std::string>& params) override;

    void build_index(const Dataset& dataset) override;
    void load_index(const std::string& filename) override;
    void save_index(const std::string& filename) override;

    void insert_vector(const Vector& vector, size_t id) override;
    void update_vector(size_t id, const Vector& new_vector) override;
    void delete_vector(size_t id) override;
    void batch_delete(const std::vector<size_t>& ids);
    void batch_update(const std::vector<UpdateOperation>& operations) override;

    SearchResult search(const Vector& query, size_t k) override;
    std::vector<SearchResult> batch_search(const std::vector<Vector>& queries, size_t k) override;

    UpdateMetrics get_metrics() override;
    void reset_metrics() override;
    
    bool supports_insert() const override { return true; }
    bool supports_update() const override { return true; }
    bool supports_delete() const override { return true; }
    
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
    // HNSW specific members
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index_;
    std::unique_ptr<hnswlib::SpaceInterface<float>> space_;  // Can be L2Space or InnerProductSpace
    
    // Configuration parameters
    size_t M_ = 16;                    // Number of bi-directional links for each node
    size_t ef_construction_ = 200;     // Size of the dynamic candidate list
    size_t ef_search_ = 50;           // Size of the dynamic candidate list for search
    size_t max_elements_ = 1000000;   // Maximum number of elements
    size_t dimension_ = 128;          // Vector dimension
    size_t num_threads_ = 96;         // OpenMP threads for build (honors --threads)
    std::string metric_type_ = "L2";  // Distance metric: "L2" or "IP" (inner product/MIPS)
    
    // ID mapping for deletion support
    std::unordered_map<size_t, size_t> id_to_internal_;  // external_id -> internal_id
    std::unordered_map<size_t, size_t> internal_to_id_;  // internal_id -> external_id
    size_t next_internal_id_ = 0;
    mutable std::mutex id_mutex_;  // protects maps + next_internal_id_ for parallel inserts
    
    UpdateMetrics metrics_;
};

} // namespace vub