#include "mnru_adapter.hpp"
#include <iostream>
#include <stdexcept>
#include <chrono>
#include <algorithm>

namespace vub {

MNRUAdapter::MNRUAdapter() 
    : space_(nullptr)
    , index_(nullptr)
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
    // unique_ptr handles cleanup automatically
    // Order matters: index_ must be destroyed before space_
    index_.reset();
    space_.reset();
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
    
    // Ensure we have enough capacity for future insertions
    max_elements_ = std::max(max_elements_, dataset_size + 10000);
    
    // Create L2 space
    space_ = std::make_unique<hnswlib::L2Space>(dimension_);
    
    // Create HNSW index
    // MN-RU uses the same constructor as standard HNSW
    index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
        space_.get(),
        max_elements_,
        M_,
        ef_construction_
    );
    
    // Set search ef parameter
    index_->setEf(ef_search_);
    
    // Insert all vectors
    for (size_t i = 0; i < dataset_size; ++i) {
        const auto& vec = dataset[i];
        index_->addPoint(vec.raw_data(), i);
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
    
    space_ = std::make_unique<hnswlib::L2Space>(dimension_);
    index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
        space_.get(),
        filename
    );
    index_->setEf(ef_search_);
    
    current_count_ = index_->getCurrentElementCount();
    index_built_ = true;
}

void MNRUAdapter::save_index(const std::string& filename) {
    if (!index_built_ || !index_) {
        throw std::runtime_error("Cannot save index that hasn't been built");
    }
    index_->saveIndex(filename);
}

void MNRUAdapter::insert_vector(const Vector& vector, size_t id) {
    if (!index_built_ || !index_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Check if we need to resize
    if (current_count_ >= max_elements_) {
        // HNSW doesn't support dynamic resize well, so we need to handle this
        throw std::runtime_error("Index capacity exceeded. Cannot insert more vectors.");
    }
    
    // Add point to index
    // Note: MN-RU's addPoint will call updatePoint if label already exists
    index_->addPoint(vector.raw_data(), id);
    current_count_++;
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    double current_latency = duration.count() / 1000.0;
    
    total_insert_time_ms_ += current_latency;
    insert_count_++;
    metrics_.insert_latency_ms = total_insert_time_ms_ / insert_count_;
}

void MNRUAdapter::update_vector(size_t id, const Vector& new_vector) {
    if (!index_built_ || !index_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // MN-RU's addPoint automatically handles updates via updatePoint
    // when the label already exists
    index_->addPoint(new_vector.raw_data(), id);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    double current_latency = duration.count() / 1000.0;
    
    total_update_time_ms_ += current_latency;
    update_count_++;
    metrics_.update_latency_ms = total_update_time_ms_ / update_count_;
}

void MNRUAdapter::delete_vector(size_t id) {
    if (!index_built_ || !index_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Use mark delete (lazy deletion)
    index_->markDelete(id);
    if (current_count_ > 0) {
        current_count_--;
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    double current_latency = duration.count() / 1000.0;
    
    total_delete_time_ms_ += current_latency;
    delete_count_++;
    metrics_.delete_latency_ms = total_delete_time_ms_ / delete_count_;
}

void MNRUAdapter::batch_delete(const std::vector<size_t>& ids) {
    if (!index_built_ || !index_) {
        throw std::runtime_error("Index not built");
    }
    if (ids.empty()) return;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    for (size_t id : ids) {
        try {
            index_->markDelete(id);
            if (current_count_ > 0) {
                current_count_--;
            }
        } catch (const std::exception& e) {
            // Log but continue with other deletions
            std::cerr << "Warning: Failed to delete ID " << id << ": " << e.what() << std::endl;
        }
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    double total_latency = duration.count() / 1000.0;
    
    total_delete_time_ms_ += total_latency;
    delete_count_ += ids.size();
    metrics_.delete_latency_ms = total_delete_time_ms_ / delete_count_;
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
    if (!index_built_ || !index_) {
        throw std::runtime_error("Index not built");
    }
    
    SearchResult result;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Perform k-NN search
    auto knn_result = index_->searchKnn(query.raw_data(), k);
    
    // Convert results (note: priority queue returns furthest first)
    result.neighbors.reserve(k);
    result.distances.reserve(k);
    
    std::vector<std::pair<float, size_t>> temp_results;
    temp_results.reserve(k);
    
    while (!knn_result.empty()) {
        auto& top = knn_result.top();
        temp_results.emplace_back(top.first, top.second);
        knn_result.pop();
    }
    
    // Reverse to get closest first
    std::reverse(temp_results.begin(), temp_results.end());
    
    for (const auto& [dist, label] : temp_results) {
        result.neighbors.push_back(label);
        result.distances.push_back(dist);
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    result.search_time_ms = duration.count() / 1000.0;
    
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
    metrics_.index_size_bytes = get_index_size();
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
    if (!index_) return 0;
    
    // Estimate memory usage based on index structure
    // Each element: vector data + links + label
    size_t vector_size = dimension_ * sizeof(float);
    size_t links_size = (M_ * 2 + M_) * sizeof(unsigned int); // level 0 + avg other levels
    size_t per_element = vector_size + links_size + sizeof(size_t);
    
    return current_count_ * per_element;
}

size_t MNRUAdapter::get_index_size() const {
    return current_count_;
}

// Register the adapter
REGISTER_ADAPTER("mnru", MNRUAdapter);

} // namespace vub
