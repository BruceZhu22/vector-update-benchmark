#include "hnsw_adapter.hpp"
#include <omp.h>

namespace vub {

HNSWAdapter::HNSWAdapter() {
    // Default constructor - index will be initialized in build_index
}

std::string HNSWAdapter::get_algorithm_name() const {
    return "HNSW";
}

std::string HNSWAdapter::get_algorithm_version() const {
    return "hnswlib-0.8.0";
}

void HNSWAdapter::set_parameters(const std::unordered_map<std::string, std::string>& params) {
    for (const auto& [key, value] : params) {
        if (key == "M") {
            M_ = std::stoul(value);
        } else if (key == "ef_construction") {
            ef_construction_ = std::stoul(value);
        } else if (key == "ef_search") {
            ef_search_ = std::stoul(value);
        } else if (key == "max_elements") {
            max_elements_ = std::stoul(value);
        } else if (key == "metric" || key == "metric_type") {
            metric_type_ = value;  // "L2" or "IP"
        } else if (key == "tight_alloc") {
            tight_alloc_ = (value == "true" || value == "1");
        }
    }
}

void HNSWAdapter::build_index(const Dataset& dataset) {
    auto start = std::chrono::high_resolution_clock::now();
    
    if (dataset.size() == 0) {
        throw std::runtime_error("Cannot build index from empty dataset");
    }
    
    // Initialize space and index based on metric type
    dimension_ = dataset[0].dimension();
    if (metric_type_ == "IP" || metric_type_ == "ip" || metric_type_ == "MIPS" || metric_type_ == "mips" || metric_type_ == "inner_product") {
        space_ = std::make_unique<hnswlib::InnerProductSpace>(dimension_);
        std::cout << "HNSW: Using Inner Product (MIPS) distance" << std::endl;
    } else {
        space_ = std::make_unique<hnswlib::L2Space>(dimension_);
        std::cout << "HNSW: Using L2 distance" << std::endl;
    }
    
    size_t dataset_size = dataset.size();
    if (!tight_alloc_)
        max_elements_ = std::max(max_elements_, dataset_size * 2); // Allow for growth
    else
        max_elements_ = std::max(max_elements_, dataset_size + 1000);
    
    index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
        space_.get(), max_elements_, M_, ef_construction_);
    
    // Add vectors to index (multi-threaded)
    // First vector must be added single-threaded to initialize
    if (dataset_size > 0) {
        index_->addPoint(dataset[0].raw_data(), 0);
        id_to_internal_[0] = 0;
        internal_to_id_[0] = 0;
    }
    
    // Add remaining vectors in parallel
    #pragma omp parallel for schedule(dynamic) num_threads(96)
    for (size_t i = 1; i < dataset_size; ++i) {
        const auto& vector = dataset[i];
        index_->addPoint(vector.raw_data(), i);
    }
    
    // Update mappings (single-threaded)
    for (size_t i = 1; i < dataset_size; ++i) {
        id_to_internal_[i] = i;
        internal_to_id_[i] = i;
    }
    
    next_internal_id_ = dataset_size;
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    metrics_.build_time_sec = duration.count() / 1000.0;
}

void HNSWAdapter::load_index(const std::string& filename) {
    if (!space_) {
        throw std::runtime_error("Space not initialized. Call build_index first or set dimension.");
    }
    
    index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), filename);
}

void HNSWAdapter::save_index(const std::string& filename) {
    if (!index_) {
        throw std::runtime_error("No index to save");
    }
    index_->saveIndex(filename);
}

void HNSWAdapter::insert_vector(const Vector& vector, size_t id) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    if (vector.dimension() != dimension_) {
        throw std::runtime_error("Vector dimension mismatch");
    }
    
    // Map external ID to internal ID
    size_t internal_id = next_internal_id_++;
    id_to_internal_[id] = internal_id;
    internal_to_id_[internal_id] = id;
    
    // Add to index
    index_->addPoint(vector.raw_data(), internal_id);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    metrics_.insert_latency_ms = duration.count() / 1000.0;
}

void HNSWAdapter::update_vector(size_t id, const Vector& new_vector) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // Find internal ID
    auto it = id_to_internal_.find(id);
    if (it == id_to_internal_.end()) {
        throw std::runtime_error("Vector ID not found: " + std::to_string(id));
    }
    
    if (new_vector.dimension() != dimension_) {
        throw std::runtime_error("Vector dimension mismatch");
    }
    
    // Update the vector (hnswlib doesn't have direct update, so we delete and re-add)
    delete_vector(id);
    insert_vector(new_vector, id);
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    metrics_.update_latency_ms = duration.count() / 1000.0;
}

void HNSWAdapter::delete_vector(size_t id) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    auto it = id_to_internal_.find(id);
    if (it != id_to_internal_.end()) {
        size_t internal_id = it->second;
        
        // Mark as deleted in hnswlib
        index_->markDelete(internal_id);
        
        // Remove from mappings
        internal_to_id_.erase(internal_id);
        id_to_internal_.erase(it);
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    metrics_.delete_latency_ms = duration.count() / 1000.0;
}

void HNSWAdapter::batch_delete(const std::vector<size_t>& ids) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    if (ids.empty()) return;
    
    auto start = std::chrono::high_resolution_clock::now();
    
    // HNSW doesn't have native batch delete, but we can optimize by reducing timing overhead
    for (size_t id : ids) {
        auto it = id_to_internal_.find(id);
        if (it != id_to_internal_.end()) {
            size_t internal_id = it->second;
            index_->markDelete(internal_id);
            internal_to_id_.erase(internal_id);
            id_to_internal_.erase(it);
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    metrics_.delete_latency_ms = duration.count() / 1000.0;
}

void HNSWAdapter::batch_update(const std::vector<UpdateOperation>& operations) {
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

SearchResult HNSWAdapter::search(const Vector& query, size_t k) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    if (query.dimension() != dimension_) {
        throw std::runtime_error("Query dimension mismatch");
    }
    
    // Set search parameters
    index_->setEf(ef_search_);
    
    // Perform search
    auto result = index_->searchKnn(query.raw_data(), k);
    
    // Convert internal IDs back to external IDs
    std::vector<size_t> neighbors;
    std::vector<float> distances;
    
    while (!result.empty()) {
        auto [dist, internal_id] = result.top();
        result.pop();
        
        auto it = internal_to_id_.find(internal_id);
        if (it != internal_to_id_.end()) {
            neighbors.insert(neighbors.begin(), it->second);  // Reverse order (closest first)
            distances.insert(distances.begin(), dist);
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    
    SearchResult search_result(neighbors, distances);
    search_result.search_time_ms = duration.count() / 1000.0;
    
    return search_result;
}

std::vector<SearchResult> HNSWAdapter::batch_search(const std::vector<Vector>& queries, size_t k) {
    std::vector<SearchResult> results;
    results.reserve(queries.size());
    
    for (const auto& query : queries) {
        results.push_back(search(query, k));
    }
    
    return results;
}

UpdateMetrics HNSWAdapter::get_metrics() {
    metrics_.memory_usage_bytes = get_memory_usage();
    metrics_.index_size_bytes = get_index_size();
    return metrics_;
}

void HNSWAdapter::reset_metrics() {
    metrics_ = UpdateMetrics{};
}

size_t HNSWAdapter::get_memory_usage() const {
    if (!index_) return 0;
    
    // Rough estimation of memory usage
    size_t memory = 0;
    memory += index_->getCurrentElementCount() * dimension_ * sizeof(float);  // Vector data
    memory += index_->getCurrentElementCount() * M_ * 2 * sizeof(size_t);    // Graph connections
    memory += id_to_internal_.size() * (sizeof(size_t) * 2);               // ID mappings
    
    return memory;
}

size_t HNSWAdapter::get_index_size() const {
    return get_memory_usage(); // For in-memory index, same as memory usage
}

DegreeStats HNSWAdapter::get_degree_stats() const {
    DegreeStats stats;
    if (!index_) return stats;
    
    size_t count = index_->getCurrentElementCount();
    if (count == 0) return stats;
    
    stats.total_nodes = count;
    stats.max_degree = 0;
    stats.min_degree = SIZE_MAX;
    size_t total_degree = 0;
    stats.count_low_degree = 0;
    
    for (size_t i = 0; i < count; i++) {
        // Get link list at level 0
        auto* ll = index_->get_linklist0(i);
        size_t degree = index_->getListCount(ll);
        
        total_degree += degree;
        if (degree > stats.max_degree) stats.max_degree = degree;
        if (degree < stats.min_degree) stats.min_degree = degree;
        if (degree < 2) stats.count_low_degree++;
    }
    
    stats.avg_degree = static_cast<double>(total_degree) / count;
    return stats;
}

void HNSWAdapter::set_ef_search(size_t ef) {
    ef_search_ = ef;
    if (index_) {
        index_->setEf(ef);
    }
}

long HNSWAdapter::get_distance_computations() const {
    if (!index_) return 0;
    return index_->metric_distance_computations.load();
}

void HNSWAdapter::reset_distance_computations() {
    if (index_) {
        index_->metric_distance_computations.store(0);
    }
}

// Register the adapter
REGISTER_ADAPTER("hnsw", HNSWAdapter)

} // namespace vub