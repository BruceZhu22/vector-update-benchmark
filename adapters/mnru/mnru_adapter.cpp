// MN-RU Adapter Implementation
// Uses the MN-RU hnswlib_method7 implementation

#include "mnru_adapter.hpp"
#include <iostream>
#include <stdexcept>
#include <chrono>
#include <algorithm>
#include <omp.h>

// Isolate MN-RU's hnswlib_method7 from vanilla HNSW / Wolverine (same symbol
// names under namespace hnswlib). Without this, ODR merges mismatched
// HierarchicalNSW layouts and markDelete hits system_error(Invalid argument).
#define hnswlib mnru_hnswlib
#include "hnswlib/hnswlib.h"

namespace vub {

// Cast helpers — hnswlib macro expands to mnru_hnswlib
#define MNRU_INDEX() (static_cast<hnswlib::HierarchicalNSW<float>*>(index_ptr_))

MNRUAdapter::MNRUAdapter() 
    : space_ptr_(nullptr)
    , index_ptr_(nullptr)
    , index_built_(false)
    , dimension_(0)
    , max_elements_(100000)
    , M_(16)
    , ef_construction_(200)
    , ef_search_(50)
    , current_count_(0) {
    reset_metrics();
}

MNRUAdapter::~MNRUAdapter() {
    // Clean up in correct order
    if (index_ptr_) {
        delete MNRU_INDEX();
        index_ptr_ = nullptr;
    }
    if (space_ptr_) {
        // Space can be either L2Space or InnerProductSpace
        delete static_cast<hnswlib::SpaceInterface<float>*>(space_ptr_);
        space_ptr_ = nullptr;
    }
}

void MNRUAdapter::set_parameters(const std::unordered_map<std::string, std::string>& params) {
    for (const auto& [key, value] : params) {
        if (key == "M") {
            M_ = std::stoul(value);
        } else if (key == "ef_construction") {
            ef_construction_ = std::stoul(value);
        } else if (key == "ef_search" || key == "ef") {
            ef_search_ = std::stoul(value);
        } else if (key == "max_elements") {
            max_elements_ = std::stoul(value);
        } else if (key == "num_threads" || key == "threads") {
            num_threads_ = std::max<size_t>(1, std::stoul(value));
        } else if (key == "metric" || key == "metric_type") {
            metric_type_ = value;  // "L2" or "IP"
        }
    }
}

void MNRUAdapter::build_index(const Dataset& dataset) {
    if (dataset.empty()) {
        throw std::runtime_error("Cannot build index from empty dataset");
    }
    
    auto build_start = std::chrono::high_resolution_clock::now();
    
    dimension_ = dataset.dimension();
    size_t dataset_size = dataset.size();
    
    // Respect harness-preset capacity (e.g. total_n+headroom). Only raise if too small.
    // Do NOT multiply by 10: that allocates link_list_locks_[10N] and can break deletes
    // with system_error(Invalid argument) on large indexes.
    max_elements_ = std::max(max_elements_, dataset_size);
    
    // Create space based on metric type
    bool use_ip = (metric_type_ == "IP" || metric_type_ == "ip" || 
                   metric_type_ == "MIPS" || metric_type_ == "mips" || 
                   metric_type_ == "inner_product");
    if (use_ip) {
        space_ptr_ = new hnswlib::InnerProductSpace(dimension_);
        std::cout << "MN-RU: Using Inner Product (MIPS) distance" << std::endl;
    } else {
        space_ptr_ = new hnswlib::L2Space(dimension_);
        std::cout << "MN-RU: Using L2 distance" << std::endl;
    }
    
    // Cast helper macro needs update for space type
    hnswlib::SpaceInterface<float>* space = static_cast<hnswlib::SpaceInterface<float>*>(space_ptr_);
    
    // Create HNSW index using MN-RU's method7 implementation
    // CRITICAL: Enable allow_replace_deleted for MN-RU's repair mechanism
    // This allows deleted slots to be reused and triggers repairConnectionsForUpdate
    index_ptr_ = new hnswlib::HierarchicalNSW<float>(
        space,
        max_elements_,
        M_,
        ef_construction_,
        100,   // random_seed
        true   // allow_replace_deleted - KEY for MN-RU!
    );
    
    // Set search ef parameter
    MNRU_INDEX()->setEf(ef_search_);
    
    // Insert all vectors (multi-threaded)
    // First vector must be added single-threaded to initialize
    if (dataset_size > 0) {
        MNRU_INDEX()->addPoint(dataset[0].raw_data(), 0);
    }
    
    // Add remaining vectors in parallel (honor --threads via num_threads_)
    #pragma omp parallel for schedule(dynamic) num_threads(num_threads_)
    for (size_t i = 1; i < dataset_size; ++i) {
        const auto& vec = dataset[i];
        MNRU_INDEX()->addPoint(vec.raw_data(), i);
    }
    
    current_count_ = dataset_size;
    index_built_ = true;
    
    auto build_end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
    metrics_.build_time_sec = duration.count() / 1000.0;
}

void MNRUAdapter::load_index(const std::string& filename) {
    if (dimension_ == 0) {
        throw std::runtime_error("Dimension must be set before loading index");
    }
    
    // Create space based on metric type
    bool use_ip = (metric_type_ == "IP" || metric_type_ == "ip" || 
                   metric_type_ == "MIPS" || metric_type_ == "mips" || 
                   metric_type_ == "inner_product");
    if (use_ip) {
        space_ptr_ = new hnswlib::InnerProductSpace(dimension_);
    } else {
        space_ptr_ = new hnswlib::L2Space(dimension_);
    }
    hnswlib::SpaceInterface<float>* space = static_cast<hnswlib::SpaceInterface<float>*>(space_ptr_);
    
    index_ptr_ = new hnswlib::HierarchicalNSW<float>(
        space,
        filename
    );
    MNRU_INDEX()->setEf(ef_search_);
    
    current_count_ = MNRU_INDEX()->getCurrentElementCount();
    index_built_ = true;
}

void MNRUAdapter::save_index(const std::string& filename) {
    if (!index_built_ || !index_ptr_) {
        throw std::runtime_error("No index built to save");
    }
    MNRU_INDEX()->saveIndex(filename);
}

void MNRUAdapter::insert_vector(const Vector& vector, size_t id) {
    if (!index_built_ || !index_ptr_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // Use replace_deleted=false to use full addPoint logic (builds proper connections)
    // When true, it uses updatePoint which only does local repair and results in lower degree
    // Trade-off: memory grows slightly since deleted slots aren't reused, but recall is better
    MNRU_INDEX()->addPoint(vector.raw_data(), id, false);  // replace_deleted=false for full insert
    current_count_++;
    insert_count_++;
    
    auto end = std::chrono::high_resolution_clock::now();
    total_insert_time_ms_ += std::chrono::duration<double, std::milli>(end - start).count();
}

void MNRUAdapter::update_vector(size_t id, const Vector& new_vector) {
    if (!index_built_ || !index_ptr_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // Use MN-RU's updatePoint method which internally calls repairConnectionsForUpdate
    // Note: updatePoint already handles the repair, no need to call repairConnectionsForUpdate separately
    // The updateNeighborProbability=1.0 means always update neighbors
    MNRU_INDEX()->updatePoint(new_vector.raw_data(), id, 1.0f);
    
    update_count_++;
    
    auto end = std::chrono::high_resolution_clock::now();
    total_update_time_ms_ += std::chrono::duration<double, std::milli>(end - start).count();
}

void MNRUAdapter::delete_vector(size_t id) {
    if (!index_built_ || !index_ptr_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // Use markDelete for soft deletion
    MNRU_INDEX()->markDelete(id);
    if (current_count_ > 0) {
        current_count_--;
    }
    delete_count_++;
    
    auto end = std::chrono::high_resolution_clock::now();
    total_delete_time_ms_ += std::chrono::duration<double, std::milli>(end - start).count();
}

void MNRUAdapter::batch_delete(const std::vector<size_t>& ids) {
    for (size_t id : ids) {
        delete_vector(id);
    }
}

void MNRUAdapter::batch_update(const std::vector<UpdateOperation>& operations) {
    for (const auto& op : operations) {
        switch (op.type) {
            case UpdateType::INSERT:
                insert_vector(op.new_vector, op.vector_id);
                break;
            case UpdateType::UPDATE:
                update_vector(op.vector_id, op.new_vector);
                break;
            case UpdateType::DELETE:
                delete_vector(op.vector_id);
                break;
        }
    }
}

SearchResult MNRUAdapter::search(const Vector& query, size_t k) {
    SearchResult result;
    
    if (!index_built_ || !index_ptr_) {
        return result;
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // Set ef for search
    MNRU_INDEX()->setEf(std::max(k, ef_search_));
    
    // Perform search
    auto knn_result = MNRU_INDEX()->searchKnn(query.raw_data(), k);
    
    // Extract results (knn_result is a priority queue)
    result.neighbors.reserve(knn_result.size());
    result.distances.reserve(knn_result.size());
    
    std::vector<std::pair<float, size_t>> sorted_results;
    while (!knn_result.empty()) {
        auto top = knn_result.top();
        sorted_results.push_back({top.first, top.second});
        knn_result.pop();
    }
    
    // Reverse to get nearest first
    std::reverse(sorted_results.begin(), sorted_results.end());
    
    for (const auto& [dist, id] : sorted_results) {
        result.neighbors.push_back(id);
        result.distances.push_back(dist);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    result.search_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    return result;
}

std::vector<SearchResult> MNRUAdapter::batch_search(const std::vector<Vector>& queries, size_t k) {
    std::vector<SearchResult> results;
    results.reserve(queries.size());
    
    for (const auto& query : queries) {
        results.push_back(search(query, k));
    }
    
    return results;
}

UpdateMetrics MNRUAdapter::get_metrics() {
    metrics_.memory_usage_bytes = get_memory_usage();
    metrics_.index_size_bytes = get_index_size() * dimension_ * sizeof(float);
    
    // Store counts as custom metrics
    metrics_.add_custom_metric("insert_count", static_cast<double>(insert_count_));
    metrics_.add_custom_metric("update_count", static_cast<double>(update_count_));
    metrics_.add_custom_metric("delete_count", static_cast<double>(delete_count_));
    
    if (insert_count_ > 0) {
        metrics_.insert_latency_ms = total_insert_time_ms_ / insert_count_;
    }
    if (update_count_ > 0) {
        metrics_.update_latency_ms = total_update_time_ms_ / update_count_;
    }
    if (delete_count_ > 0) {
        metrics_.delete_latency_ms = total_delete_time_ms_ / delete_count_;
    }
    
    return metrics_;
}

void MNRUAdapter::reset_metrics() {
    metrics_ = UpdateMetrics{};
    insert_count_ = 0;
    update_count_ = 0;
    delete_count_ = 0;
    total_insert_time_ms_ = 0.0;
    total_update_time_ms_ = 0.0;
    total_delete_time_ms_ = 0.0;
}

size_t MNRUAdapter::get_memory_usage() const {
    if (!index_ptr_) return 0;
    
    // Estimate based on HNSW structure
    size_t vector_size = current_count_ * dimension_ * sizeof(float);
    size_t link_size = current_count_ * M_ * 2 * sizeof(unsigned int);  // Approximate
    return vector_size + link_size;
}

size_t MNRUAdapter::get_index_size() const {
    return current_count_;
}

DegreeStats MNRUAdapter::get_degree_stats() const {
    DegreeStats stats;
    if (!index_ptr_) return stats;
    
    auto* index = MNRU_INDEX();
    size_t count = index->cur_element_count;
    if (count == 0) return stats;
    
    stats.total_nodes = count;
    stats.max_degree = 0;
    stats.min_degree = SIZE_MAX;
    size_t total_degree = 0;
    stats.count_low_degree = 0;
    
    for (size_t i = 0; i < count; i++) {
        // Get link list at level 0
        auto* ll = index->get_linklist0(i);
        size_t degree = index->getListCount(ll);
        
        total_degree += degree;
        if (degree > stats.max_degree) stats.max_degree = degree;
        if (degree < stats.min_degree) stats.min_degree = degree;
        if (degree < 2) stats.count_low_degree++;
    }
    
    stats.avg_degree = static_cast<double>(total_degree) / count;
    return stats;
}

void MNRUAdapter::set_ef_search(size_t ef) {
    ef_search_ = ef;
    if (index_ptr_) {
        MNRU_INDEX()->setEf(ef);
    }
}

long MNRUAdapter::get_distance_computations() const {
    if (!index_ptr_) return 0;
    return MNRU_INDEX()->metric_distance_computations.load();
}

void MNRUAdapter::reset_distance_computations() {
    if (index_ptr_) {
        MNRU_INDEX()->metric_distance_computations.store(0);
    }
}

// Static registration using the REGISTER_ADAPTER macro pattern
namespace {
    static bool mnru_registered = []() {
        ::vub::AdapterFactory::instance().register_adapter("mnru", []() {
            return std::make_unique<MNRUAdapter>();
        });
        return true;
    }();
}

} // namespace vub
