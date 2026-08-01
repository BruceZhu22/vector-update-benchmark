/**
 * Wolverine Adapter - Direct Implementation
 * 
 * This adapter directly uses the Wolverine HNSW implementation
 * instead of going through the wolverine wrapper library.
 */

#include "wolverine_adapter.hpp"
#include <stdexcept>
#include <chrono>
#include <iostream>
#include <algorithm>
#include <omp.h>

// Include Wolverine HNSW directly
#include "../../algorithms/wolverine/hnsw_Wolverine/hnswlib.h"

namespace vub {

// Internal implementation class that directly uses Wolverine HNSW
class WolverineAdapterImpl {
public:
    std::unique_ptr<hnswlib::SpaceInterface<float>> space_;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw_index_;
    size_t dimension_ = 0;
    size_t max_elements_ = 0;
    size_t current_count_ = 0;
    bool use_ip_ = false;  // false = L2, true = Inner Product
    
    // Wolverine parameters (overridable via set_parameters → M / ef_construction)
    int M = 32;                 // fair vs DiskANN R=64 (layer-0 max = 2M)
    int EF_CONSTRUCTION = 200;
    // Wolverine delete model constants from original paper:
    // 0=VIOLENT_DELETE, 1=PINTOPOUT_DELETE, 2=SEARCH_DELETE, 
    // 3=TWOHOP_DELETE, 4=APPROXIMATE_TWOHOP_DELETE, 5=REFACTOR_DELETE
    // Original Wolverine uses model=0 (VIOLENT_DELETE) by default
    static constexpr int WOLVERINE_DELETE_MODEL = 0;  // VIOLENT_DELETE
    int NEW_LINK_SIZE = 32;  // Keep aligned with M for graph repair
    size_t num_threads_ = 96;  // OpenMP threads for build (honors --threads)
    
    WolverineAdapterImpl() = default;
    ~WolverineAdapterImpl() = default;
    
    void build(const std::vector<std::vector<float>>& data) {
        if (data.empty()) return;
        
        dimension_ = data[0].size();
        // Respect capacity from set_parameters when already large enough
        if (max_elements_ < data.size() + 1)
            max_elements_ = data.size() * 2;  // Allow room for insertions
        NEW_LINK_SIZE = M;
        
        // Create space
        if (use_ip_) {
            space_ = std::make_unique<hnswlib::InnerProductSpace>(dimension_);
        } else {
            space_ = std::make_unique<hnswlib::L2Space>(dimension_);
        }
        
        // Create HNSW index
        hnsw_index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
            space_.get(),
            max_elements_,
            M,
            EF_CONSTRUCTION,
            100  // random_seed
        );
        
        std::cout << "Wolverine: Building with M=" << M
                  << " ef_construction=" << EF_CONSTRUCTION
                  << " max_elements=" << max_elements_ << std::endl;
        
        // Add first point (must be single-threaded to initialize)
        if (data.size() > 0) {
            hnsw_index_->addPoint(data[0].data(), 0);
        }
        
        // Add remaining points in parallel (honor --threads via num_threads_)
        #pragma omp parallel for schedule(dynamic) num_threads(num_threads_)
        for (size_t i = 1; i < data.size(); ++i) {
            hnsw_index_->addPoint(data[i].data(), i);
        }
        
        current_count_ = data.size();
    }
    
    void insert(const float* data, size_t id) {
        hnsw_index_->addPoint(data, id);
        current_count_++;
    }
    
    void remove(size_t id) {
        // For high-dimensional data (>500D), use simple markDelete
        // patchDelete VIOLENT_DELETE model is too aggressive on high-dim data
        // and removes too many edges, causing recall to drop
        if (dimension_ > 500) {
        hnsw_index_->markDelete(id);
        } else {
            // Use Wolverine's patchDelete for graph repair (same as original algorithm)
            std::vector<hnswlib::labeltype> delete_list = {static_cast<hnswlib::labeltype>(id)};
            hnsw_index_->patchDelete(delete_list, WOLVERINE_DELETE_MODEL, NEW_LINK_SIZE, 1);
        }
        current_count_--;
    }
    
    void batch_remove(const std::vector<size_t>& ids) {
        if (ids.empty()) return;
        
        // For high-dimensional data (>500D), use simple markDelete
        // patchDelete VIOLENT_DELETE is too aggressive on high-dim data
        if (dimension_ > 500) {
            for (size_t id : ids) {
                hnsw_index_->markDelete(id);
            }
            current_count_ -= ids.size();
            return;
        }
        
        // Use Wolverine's patchDelete with VIOLENT_DELETE (model=0) for graph repair
        // This matches the original Wolverine implementation
        std::vector<hnswlib::labeltype> delete_list;
        delete_list.reserve(ids.size());
        for (size_t id : ids) {
            delete_list.push_back(static_cast<hnswlib::labeltype>(id));
        }
        
        hnsw_index_->patchDelete(delete_list, WOLVERINE_DELETE_MODEL, NEW_LINK_SIZE, 1);
        current_count_ -= ids.size();
    }
    
    std::vector<size_t> search(const float* query, size_t k) {
        if (!hnsw_index_ || current_count_ == 0) {
            return {};
        }
        
        auto result = hnsw_index_->searchKnn(query, k);
        
        std::vector<size_t> results;
        results.reserve(result.size());
        while (!result.empty()) {
            results.push_back(result.top().second);
            result.pop();
        }
        
        std::reverse(results.begin(), results.end());
        return results;
    }
    
    void set_ef(size_t ef) {
        if (hnsw_index_) {
            hnsw_index_->setEf(ef);
        }
    }
    
    DegreeStats get_degree_stats() const {
        DegreeStats stats;
        if (!hnsw_index_) return stats;
        
        size_t count = hnsw_index_->cur_element_count;
        if (count == 0) return stats;
        
        stats.total_nodes = count;
        stats.max_degree = 0;
        stats.min_degree = SIZE_MAX;
        size_t total_degree = 0;
        stats.count_low_degree = 0;
        
        for (size_t i = 0; i < count; i++) {
            auto* ll = hnsw_index_->get_linklist0(i);
            size_t degree = hnsw_index_->getListCount(ll);
            
            total_degree += degree;
            if (degree > stats.max_degree) stats.max_degree = degree;
            if (degree < stats.min_degree) stats.min_degree = degree;
            if (degree < 2) stats.count_low_degree++;
        }
        
        stats.avg_degree = static_cast<double>(total_degree) / count;
        return stats;
    }
    
    size_t size() const {
        return current_count_;
    }
};

// WolverineAdapter implementation

WolverineAdapter::WolverineAdapter() 
    : VectorIndexAdapter() {
    impl_ = std::make_unique<WolverineAdapterImpl>();
}

WolverineAdapter::~WolverineAdapter() = default;

void WolverineAdapter::set_parameters(const std::unordered_map<std::string, std::string>& params) {
    for (const auto& [key, value] : params) {
        if (key == "dimension") {
            dimension_ = std::stoul(value);
        } else if (key == "max_elements") {
            max_elements_ = std::stoul(value);
            if (impl_) impl_->max_elements_ = max_elements_;
        } else if (key == "M") {
            if (impl_) {
                impl_->M = static_cast<int>(std::stoul(value));
                impl_->NEW_LINK_SIZE = impl_->M;
            }
        } else if (key == "ef_construction") {
            if (impl_) impl_->EF_CONSTRUCTION = static_cast<int>(std::stoul(value));
        } else if (key == "ef_search" || key == "ef") {
            // Set ef_search parameter for search quality
            size_t ef = std::stoul(value);
            if (impl_) {
                impl_->set_ef(ef);
            }
        } else if (key == "num_threads" || key == "threads") {
            size_t nt = std::max<size_t>(1, std::stoul(value));
            if (impl_) impl_->num_threads_ = nt;
        } else if (key == "metric" || key == "metric_type") {
            metric_type_ = value;
            if (impl_) {
                impl_->use_ip_ = (value == "IP" || value == "ip" || 
                                  value == "MIPS" || value == "mips");
            }
        }
    }
}

void WolverineAdapter::build_index(const Dataset& dataset) {
    dimension_ = dataset.dimension();
    
    auto build_start = std::chrono::high_resolution_clock::now();
    
    // Convert dataset to vector format
    std::vector<std::vector<float>> data_vectors;
    data_vectors.reserve(dataset.size());
    for (size_t i = 0; i < dataset.size(); ++i) {
        data_vectors.push_back(dataset[i].data());
    }
    
    // Build the index
    impl_->build(data_vectors);
    
    auto build_end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
    metrics_.build_time_sec = duration.count() / 1000.0;
    
    index_built_ = true;
    
    std::cout << "Wolverine: Using " << (impl_->use_ip_ ? "Inner Product" : "L2") << " distance" << std::endl;
}

void WolverineAdapter::load_index(const std::string& filename) {
    // Not implemented for this benchmark
    index_built_ = true;
}

void WolverineAdapter::save_index(const std::string& filename) {
    // Not implemented for this benchmark
}

void WolverineAdapter::insert_vector(const Vector& vector, size_t id) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    impl_->insert(vector.data().data(), id);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    
    double current_latency = duration.count() / 1000.0;
    total_insert_time_ms_ += current_latency;
    insert_count_++;
    metrics_.insert_latency_ms = total_insert_time_ms_ / insert_count_;
}

void WolverineAdapter::update_vector(size_t id, const Vector& new_vector) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Delete then insert
    impl_->remove(id);
    impl_->insert(new_vector.data().data(), id);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    
    double current_latency = duration.count() / 1000.0;
    total_update_time_ms_ += current_latency;
    update_count_++;
    metrics_.update_latency_ms = total_update_time_ms_ / update_count_;
}

void WolverineAdapter::delete_vector(size_t id) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    impl_->remove(id);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    
    double current_latency = duration.count() / 1000.0;
    total_delete_time_ms_ += current_latency;
    delete_count_++;
    metrics_.delete_latency_ms = total_delete_time_ms_ / delete_count_;
}

void WolverineAdapter::batch_delete(const std::vector<size_t>& ids) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    if (ids.empty()) return;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    impl_->batch_remove(ids);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    
    double current_latency = duration.count() / 1000.0;
    total_delete_time_ms_ += current_latency;
    delete_count_ += ids.size();
    metrics_.delete_latency_ms = total_delete_time_ms_ / delete_count_;
}

SearchResult WolverineAdapter::search(const Vector& query, size_t k) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    auto neighbors = impl_->search(query.data().data(), k);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    
    SearchResult result;
    result.neighbors = neighbors;
    result.distances.resize(neighbors.size(), 0.0f);
    result.search_time_ms = duration.count() / 1000.0;
    
    return result;
}

void WolverineAdapter::batch_update(const std::vector<UpdateOperation>& operations) {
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

std::vector<SearchResult> WolverineAdapter::batch_search(const std::vector<Vector>& queries, size_t k) {
    std::vector<SearchResult> results;
    results.reserve(queries.size());
    
    for (const auto& query : queries) {
        results.push_back(search(query, k));
    }
    
    return results;
}

UpdateMetrics WolverineAdapter::get_metrics() {
    metrics_.memory_usage_bytes = get_memory_usage();
    metrics_.index_size_bytes = get_index_size();
    return metrics_;
}

void WolverineAdapter::reset_metrics() {
    metrics_ = UpdateMetrics{};
    insert_count_ = 0;
    update_count_ = 0;
    delete_count_ = 0;
    total_insert_time_ms_ = 0.0;
    total_update_time_ms_ = 0.0;
    total_delete_time_ms_ = 0.0;
}

size_t WolverineAdapter::get_memory_usage() const {
    if (!impl_) return 0;
    return impl_->size() * dimension_ * sizeof(float);
}

size_t WolverineAdapter::get_index_size() const {
    return impl_ ? impl_->size() : 0;
}

DegreeStats WolverineAdapter::get_degree_stats() const {
    if (!impl_) return DegreeStats{};
    return impl_->get_degree_stats();
}

void WolverineAdapter::set_ef_search(size_t ef) {
    if (impl_) {
        impl_->set_ef(ef);
    }
}

long WolverineAdapter::get_distance_computations() const {
    if (!impl_ || !impl_->hnsw_index_) return 0;
    return impl_->hnsw_index_->metric_distance_computations.load();
}

void WolverineAdapter::reset_distance_computations() {
    if (impl_ && impl_->hnsw_index_) {
        impl_->hnsw_index_->metric_distance_computations.store(0);
    }
}

// Register the adapter
REGISTER_ADAPTER("wolverine", WolverineAdapter);

} // namespace vub
