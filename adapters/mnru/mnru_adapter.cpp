#include "mnru_adapter.hpp"
#include <iostream>
#include <stdexcept>
#include <chrono>

namespace vub {

MNRUAdapter::MNRUAdapter() 
    : VectorIndexAdapter(), index_(nullptr) {
}

MNRUAdapter::~MNRUAdapter() {
    std::cout << "[MN-RU Adapter] Destructor called" << std::endl;
    std::cout.flush();
}

void MNRUAdapter::set_parameters(const std::unordered_map<std::string, std::string>& params) {
    // Store parameters for later use
    for (const auto& [key, value] : params) {
        if (key == "dimension") {
            dimension_ = std::stoul(value);
        } else if (key == "num_trees") {
            num_trees_ = std::stoul(value);
        }
        // Add more parameter handling as needed
    }
}

void MNRUAdapter::initialize_index() {
    if (!index_) {
        try {
            index_ = mnru::create_mint_index(dimension_);
            // Don't call init here - let build_index() do it with proper max_elements
            index_initialized_ = true;
        } catch (const std::exception& e) {
            throw std::runtime_error("Failed to initialize MN-RU index: " + std::string(e.what()));
        }
    }
}

void MNRUAdapter::build_index(const Dataset& dataset) {
    dimension_ = dataset.dimension();
    
    // Create index
    index_ = mnru::create_mint_index(dimension_);
    
    // Initialize with proper config for dataset size
    size_t max_elem = dataset.size() + 10000;
    std::string config = "M=16,ef=200,max_elements=" + std::to_string(max_elem);
    index_->init(dimension_, config);
    index_initialized_ = true;
    
    // Insert all vectors
    for (size_t i = 0; i < dataset.size(); ++i) {
        std::vector<float> vec_data = dataset[i].data();
        index_->insert(vec_data, i);
    }
    
    index_built_ = true;
    metrics_.build_time_sec = 0;
}

void MNRUAdapter::load_index(const std::string& filename) {
    // Simplified implementation - in real case would load from file
    initialize_index();
    index_built_ = true;
}

void MNRUAdapter::save_index(const std::string& filename) {
    if (!index_built_) {
        throw std::runtime_error("Cannot save index that hasn't been built");
    }
    // Simplified implementation - in real case would save to file
}

void MNRUAdapter::insert_vector(const Vector& vector, size_t id) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    std::vector<float> vec_data = vector.data();
    index_->insert(vec_data, id);
    
    insert_count_++;
    metrics_.insert_latency_ms = 0;  // Placeholder
}

void MNRUAdapter::update_vector(size_t id, const Vector& new_vector) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // Convert Vector to std::vector<float> for MINT interface
        std::vector<float> vec_data = new_vector.data();
        index_->update(vec_data, id);
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        
        // Update metrics with cumulative average
        double current_latency = duration.count() / 1000.0;
        total_update_time_ms_ += current_latency;
        update_count_++;
        metrics_.update_latency_ms = total_update_time_ms_ / update_count_;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("MN-RU update failed: " + std::string(e.what()));
    }
}

void MNRUAdapter::delete_vector(size_t id) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        index_->remove(id);
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        
        // Update metrics with cumulative average
        double current_latency = duration.count() / 1000.0;
        total_delete_time_ms_ += current_latency;
        delete_count_++;
        metrics_.delete_latency_ms = total_delete_time_ms_ / delete_count_;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("MN-RU delete failed: " + std::string(e.what()));
    }
}

void MNRUAdapter::batch_delete(const std::vector<size_t>& ids) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    if (ids.empty()) return;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // MN-RU doesn't have native batch delete
        // Call delete_vector for each ID individually to ensure proper metric tracking
        for (size_t id : ids) {
            // Call the single-item delete which has proper error handling
            delete_vector(id);
        }
        
        // Note: metrics are already updated by individual delete_vector calls
        
    } catch (const std::exception& e) {
        throw std::runtime_error("MN-RU batch delete failed: " + std::string(e.what()));
    }
}

SearchResult MNRUAdapter::search(const Vector& query, size_t k) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // Convert Vector to std::vector<float> for MINT interface
        std::vector<float> query_data = query.data();
        auto search_result = index_->search(query_data, k);
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        
        // Create search result
        SearchResult result;
        result.neighbors = search_result;
        result.distances.resize(search_result.size(), 0.0f); // Distance not provided by simple interface
        result.search_time_ms = duration.count() / 1000.0;
        
        // Search metrics already stored in SearchResult
        
        return result;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("MN-RU search failed: " + std::string(e.what()));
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

std::vector<SearchResult> MNRUAdapter::batch_search(const std::vector<Vector>& queries, size_t k) {
    std::vector<SearchResult> results;
    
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
    // Reset all counters
    insert_count_ = 0;
    update_count_ = 0;
    delete_count_ = 0;
    total_insert_time_ms_ = 0.0;
    total_update_time_ms_ = 0.0;
    total_delete_time_ms_ = 0.0;
}

size_t MNRUAdapter::get_memory_usage() const {
    if (!index_) return 0;
    return index_->size() * dimension_ * sizeof(float); // Rough estimate
}

size_t MNRUAdapter::get_index_size() const {
    return index_ ? index_->size() : 0;
}

// Register the adapter within namespace
REGISTER_ADAPTER("mnru", MNRUAdapter);

} // namespace vub