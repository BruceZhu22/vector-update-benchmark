#include "wolverine_adapter.hpp"
#include <stdexcept>
#include <chrono>

namespace vub {

WolverineAdapter::WolverineAdapter() 
    : VectorIndexAdapter(), index_(nullptr) {
}

WolverineAdapter::~WolverineAdapter() = default;

void WolverineAdapter::set_parameters(const std::unordered_map<std::string, std::string>& params) {
    // Store parameters for later use
    for (const auto& [key, value] : params) {
        if (key == "dimension") {
            dimension_ = std::stoul(value);
        } else if (key == "max_elements") {
            max_elements_ = std::stoul(value);
        } else if (key == "metric" || key == "metric_type") {
            metric_type_ = value;  // "L2" or "IP"
        }
        // Add more parameter handling as needed
    }
}

void WolverineAdapter::initialize_index() {
    if (!index_) {
        try {
            // Determine metric type
            wolverine::MetricType metric = wolverine::MetricType::L2;
            if (metric_type_ == "IP" || metric_type_ == "ip" || 
                metric_type_ == "MIPS" || metric_type_ == "mips" || 
                metric_type_ == "inner_product") {
                metric = wolverine::MetricType::IP;
            }
            index_ = wolverine::create_index("", metric);
            index_initialized_ = true;
        } catch (const std::exception& e) {
            throw std::runtime_error("Failed to initialize Wolverine index: " + std::string(e.what()));
        }
    }
}

void WolverineAdapter::build_index(const Dataset& dataset) {
    dimension_ = dataset.dimension();
    initialize_index();
    
    auto build_start = std::chrono::high_resolution_clock::now();
    
    try {
        // Convert dataset to vector format
        std::vector<std::vector<float>> data_vectors;
        for (size_t i = 0; i < dataset.size(); ++i) {
            data_vectors.push_back(dataset[i].data());
        }
        
        index_->build(data_vectors);
        
        auto build_end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        metrics_.build_time_sec = duration.count() / 1000.0;
        
        index_built_ = true;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Wolverine build failed: " + std::string(e.what()));
    }
}

void WolverineAdapter::load_index(const std::string& filename) {
    // Simplified implementation - in real case would load from file
    initialize_index();
    index_built_ = true;
}

void WolverineAdapter::save_index(const std::string& filename) {
    if (!index_built_) {
        throw std::runtime_error("Cannot save index that hasn't been built");
    }
    // Simplified implementation - in real case would save to file
}

void WolverineAdapter::insert_vector(const Vector& vector, size_t id) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        index_->insert(vector.data(), id);
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        
        // Update metrics with cumulative average
        double current_latency = duration.count() / 1000.0;
        total_insert_time_ms_ += current_latency;
        insert_count_++;
        metrics_.insert_latency_ms = total_insert_time_ms_ / insert_count_;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Wolverine insert failed: " + std::string(e.what()));
    }
}

void WolverineAdapter::update_vector(size_t id, const Vector& new_vector) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        index_->update(new_vector.data(), id);
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        
        // Update metrics with cumulative average
        double current_latency = duration.count() / 1000.0;
        total_update_time_ms_ += current_latency;
        update_count_++;
        metrics_.update_latency_ms = total_update_time_ms_ / update_count_;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Wolverine update failed: " + std::string(e.what()));
    }
}

void WolverineAdapter::delete_vector(size_t id) {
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
        throw std::runtime_error("Wolverine delete failed: " + std::string(e.what()));
    }
}

void WolverineAdapter::batch_delete(const std::vector<size_t>& ids) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    if (ids.empty()) return;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        index_->batch_remove(ids);
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        
        // Update metrics with cumulative average
        double current_latency = duration.count() / 1000.0;
        total_delete_time_ms_ += current_latency;
        delete_count_ += ids.size();
        metrics_.delete_latency_ms = total_delete_time_ms_ / delete_count_;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Wolverine batch delete failed: " + std::string(e.what()));
    }
}

SearchResult WolverineAdapter::search(const Vector& query, size_t k) {
    if (!index_built_) {
        throw std::runtime_error("Index not built");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        auto search_result = index_->search(query.data(), k);
        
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
        throw std::runtime_error("Wolverine search failed: " + std::string(e.what()));
    }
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
    // Reset all counters
    insert_count_ = 0;
    update_count_ = 0;
    delete_count_ = 0;
    total_insert_time_ms_ = 0.0;
    total_update_time_ms_ = 0.0;
    total_delete_time_ms_ = 0.0;
}

size_t WolverineAdapter::get_memory_usage() const {
    if (!index_) return 0;
    return index_->size() * dimension_ * sizeof(float); // Rough estimate
}

size_t WolverineAdapter::get_index_size() const {
    return index_ ? index_->size() : 0;
}

// Register the adapter within namespace
REGISTER_ADAPTER("wolverine", WolverineAdapter);

} // namespace vub