#include "cleann_adapter.hpp"
#include "parameters.h"
#include <iostream>
#include <fstream>

namespace vub {

CleANNAdapter::CleANNAdapter() 
    : dimension_(0)
    , max_points_(1000000)
    , L_(100)
    , max_degree_(64)
    , num_clusters_(100)
    , cluster_size_(1000)
    , search_width_(50)
    , enable_tags_(true)
    , concurrent_updates_(false)
    , pq_dist_build_(false)
    , num_threads_(96)
    , operation_count_(0) {
    reset_metrics();
}

CleANNAdapter::~CleANNAdapter() {
    // Cleanup handled by smart pointers
}

void CleANNAdapter::set_parameters(const std::unordered_map<std::string, std::string>& params) {
    for (const auto& param : params) {
        if (param.first == "max_points") {
            max_points_ = std::stoull(param.second);
        } else if (param.first == "num_clusters") {
            num_clusters_ = std::stoull(param.second);
        } else if (param.first == "cluster_size") {
            cluster_size_ = std::stoull(param.second);
        } else if (param.first == "search_width") {
            search_width_ = std::stoull(param.second);
        } else if (param.first == "L") {
            L_ = std::stoull(param.second);
        } else if (param.first == "max_degree") {
            max_degree_ = std::stoull(param.second);
        } else if (param.first == "enable_tags") {
            enable_tags_ = param.second == "true";
        } else if (param.first == "concurrent_updates") {
            concurrent_updates_ = param.second == "true";
        } else if (param.first == "pq_dist_build") {
            pq_dist_build_ = param.second == "true";
        } else if (param.first == "metric" || param.first == "metric_type") {
            metric_type_ = param.second;  // "L2" or "IP"
        } else if (param.first == "num_threads" || param.first == "threads") {
            num_threads_ = std::max<size_t>(4, std::stoull(param.second));
        } else if (param.first == "tight_alloc") {
            tight_alloc_ = (param.second == "true" || param.second == "1");
        }
    }
}

void CleANNAdapter::initialize_index() {
    if (!index_ && dimension_ > 0) {
        try {
            // Create parameters - CleANN with bridge enabled for dynamic updates
            // Bridge parameters: connect old/new nodes during rolling updates
            diskann::IndexWriteParametersBuilder wp_builder(
                static_cast<uint32_t>(L_),     // search_list_size (L)
                static_cast<uint32_t>(L_),     // insert_list_size (insert L)
                static_cast<uint32_t>(max_degree_),  // max_degree (R)
                10,                            // bridge_start_lb (start bridge at 10% progress)
                30,                            // bridge_start_hb (start bridge at 30% progress)
                60,                            // bridge_end_lb (end bridge at 60% progress)
                80,                            // bridge_end_hb (end bridge at 80% progress)
                0.1f,                          // bridge_prob (10% probability - light bridging to avoid slowdown)
                static_cast<uint32_t>(max_degree_ * 0.75)  // cleaning_threshold
            );
            wp_builder.with_alpha(1.2f)        // Match DiskANN alpha
                     .with_saturate_graph(false)
                     .with_max_occlusion_size(500)
                     .with_num_threads(num_threads_)
                     .with_filter_list_size(0);
            
            auto wp = wp_builder.build();
            auto write_params = std::make_shared<diskann::IndexWriteParameters>(wp);
        
        // Pre-allocate scratch spaces with initial_search_list_size=500
        // to avoid concurrent resize crashes when benchmark tunes ef_search
        auto search_params = std::make_shared<diskann::IndexSearchParams>(
            500,                                         // initial_search_list_size (high to avoid resize)
            static_cast<uint32_t>(num_threads_)          // num_search_threads
        );
        
        // Determine metric type
        diskann::Metric metric = diskann::Metric::L2;
        if (metric_type_ == "IP" || metric_type_ == "ip" || 
            metric_type_ == "MIPS" || metric_type_ == "mips" || 
            metric_type_ == "inner_product" || metric_type_ == "INNER_PRODUCT") {
            metric = diskann::Metric::INNER_PRODUCT;
            std::cout << "CleANN: Using Inner Product (MIPS) distance" << std::endl;
        } else {
            std::cout << "CleANN: Using L2 distance" << std::endl;
        }
        
        // Create the index with specified parameters
        index_ = std::make_unique<diskann::Index<float, uint32_t>>(
            metric, dimension_, max_points_,
            write_params, search_params, 0, true, enable_tags_,
            concurrent_updates_, pq_dist_build_
        );
            
            // Enable delete operations
            index_->enable_delete();
        } catch (const std::exception& e) {
            throw std::runtime_error("Failed to initialize CleANN index: " + std::string(e.what()));
        }
    }
}

void CleANNAdapter::build_index(const Dataset& dataset) {
    if (dataset.empty()) {
        throw std::runtime_error("Cannot build index from empty dataset");
    }
    
    dimension_ = dataset.dimension();
    
    // Auto-adjust parameters based on dataset size (match DiskANN strategy)
    size_t dataset_size = dataset.size();
    if (tight_alloc_) {
        max_points_ = std::max(max_points_, dataset_size + 1000);
    } else if (dataset_size <= 10000) {
        // Very small dataset: use minimal parameters matching DiskANN
        max_points_ = dataset_size + 5000;
        L_ = 100;             // Ensure L >= k (k=10), use 100 for safety
        max_degree_ = 32;     // R = 32 for small dataset
        std::cout << "CleANN: Auto-adjusted parameters for small dataset (" << dataset_size << " vectors)\n";
        std::cout << "  - max_points: " << max_points_ << "\n";
        std::cout << "  - L: " << L_ << "\n";
        std::cout << "  - max_degree (R): " << max_degree_ << "\n";
    } else if (dataset_size < 100000) {
        max_points_ = dataset_size * 2;
        L_ = 100;
        max_degree_ = 64;
    } else {
        // Large dataset: ensure we have space for updates (at least 50% extra)
        if (max_points_ <= dataset_size) {
            max_points_ = static_cast<size_t>(dataset_size * 1.5);
        }
        std::cout << "CleANN: Using max_points=" << max_points_ << " for " << dataset_size << " vectors\n";
    }
    
    initialize_index();
    
    auto build_start = std::chrono::high_resolution_clock::now();
    
    try {
        // Prepare data in continuous memory layout
        std::vector<float> data_flat;
        std::vector<uint32_t> tags;
        data_flat.reserve(dataset.size() * dimension_);
        tags.reserve(dataset.size());
        
        for (size_t i = 0; i < dataset.size(); ++i) {
            const auto& vec_data = dataset[i].data();
            data_flat.insert(data_flat.end(), vec_data.begin(), vec_data.end());
            tags.push_back(static_cast<uint32_t>(i)); // Tags match vector IDs (0-based)
        }
        
        // Build the index using CleANN's approach
        index_->build(data_flat.data(), dataset.size(), tags);
        
        auto build_end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        
        metrics_.build_time_sec = duration.count() / 1000.0;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("CleANN build failed: " + std::string(e.what()));
    }
}

void CleANNAdapter::load_index(const std::string& filename) {
    try {
        if (index_) {
            index_->load(filename.c_str(), 96, L_);  // num_threads=96, search_l=L_
        } else {
            throw std::runtime_error("Index not initialized");
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("CleANN load failed: " + std::string(e.what()));
    }
}

void CleANNAdapter::save_index(const std::string& filename) {
    try {
        if (index_) {
            index_->save(filename.c_str());
        } else {
            throw std::runtime_error("Index not built");
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("CleANN save failed: " + std::string(e.what()));
    }
}

void CleANNAdapter::insert_vector(const Vector& vector, size_t id) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        auto data = vector_to_cleann_format(vector);
        index_->insert_point(data.data(), static_cast<uint32_t>(id));
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::INSERT);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Insert operation failed: " + std::string(e.what()));
    }
}

void CleANNAdapter::update_vector(size_t id, const Vector& new_vector) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // CleANN update is delete + insert
        index_->lazy_delete(static_cast<uint32_t>(id));
        auto data = vector_to_cleann_format(new_vector);
        index_->insert_point(data.data(), static_cast<uint32_t>(id));
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::UPDATE);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Update operation failed: " + std::string(e.what()));
    }
}

void CleANNAdapter::delete_vector(size_t id) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        index_->lazy_delete(static_cast<uint32_t>(id));
        
        // Note: For single deletes, we don't call consolidate_deletes immediately
        // because it's expensive. The caller should either:
        // 1. Use batch_delete for multiple deletions (which calls consolidate)
        // 2. Manually call consolidate_deletes periodically
        // This matches how CleANN is designed to be used.
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::DELETE);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Delete operation failed: " + std::string(e.what()));
    }
}

void CleANNAdapter::batch_delete(const std::vector<size_t>& ids) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    if (ids.empty()) return;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // CleANN supports native batch delete
        std::vector<uint32_t> tags;
        tags.reserve(ids.size());
        for (size_t id : ids) {
            tags.push_back(static_cast<uint32_t>(id));
        }
        
        std::vector<uint32_t> failed_tags;
        index_->lazy_delete(tags, failed_tags);
        
        if (!failed_tags.empty()) {
            std::cerr << "Warning: " << failed_tags.size() << " deletions failed" << std::endl;
        }
        
        // =====================================================================
        // CRITICAL FIX: Call consolidate_deletes to repair graph after deletions
        // Without this, deleted nodes remain in the graph and recall drops!
        // =====================================================================
        // Create parameters for consolidation
        diskann::IndexWriteParametersBuilder wp_builder(
            static_cast<uint32_t>(L_),     // search_list_size (L)
            static_cast<uint32_t>(L_),     // insert_list_size
            static_cast<uint32_t>(max_degree_),  // max_degree
            10, 30, 60, 80,  // bridge parameters (not used for consolidate)
            0.1f,  // bridge_prob
            static_cast<uint32_t>(max_degree_ * 0.75)  // cleaning_threshold
        );
        wp_builder.with_alpha(1.2f)
                 .with_saturate_graph(false)
                 .with_max_occlusion_size(500)
                 .with_num_threads(96);
        auto wp = wp_builder.build();
        
        // Consolidate deletes - this repairs the graph by reconnecting neighbors
        auto report = index_->consolidate_deletes(wp);
        if (report._status != diskann::consolidation_report::status_code::SUCCESS) {
            std::cerr << "Warning: consolidate_deletes returned non-success status" << std::endl;
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::DELETE);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Batch delete operation failed: " + std::string(e.what()));
    }
}

void CleANNAdapter::batch_update(const std::vector<UpdateOperation>& operations) {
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

SearchResult CleANNAdapter::search(const Vector& query, size_t k) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    if (query.dimension() != dimension_) {
        throw std::runtime_error("Query dimension mismatch: expected " + std::to_string(dimension_) + 
                                 ", got " + std::to_string(query.dimension()));
    }
    
    SearchResult result;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // Get raw query data directly
        const float* query_data = query.raw_data();
        
        // Prepare result containers  
        std::vector<uint32_t> tags(k);       // Tags (external IDs)
        std::vector<float> distances(k);
        std::vector<float*> res_vectors;     // Empty - we don't need result vectors
        
        // CRITICAL FIX: Use search_with_tags instead of search
        // search() returns internal location IDs which get reused after delete
        // search_with_tags() returns the actual tag IDs that we use as external IDs
        size_t num_results = index_->search_with_tags(
            query_data, k, static_cast<uint32_t>(L_), 
            tags.data(), distances.data(), res_vectors, false);
        
        // Convert results - only use valid results returned
        result.neighbors.reserve(num_results);
        result.distances.reserve(num_results);
        
        for (size_t i = 0; i < num_results; ++i) {
            result.neighbors.push_back(static_cast<size_t>(tags[i]));
            result.distances.push_back(distances[i]);
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        result.search_time_ms = duration.count() / 1000.0;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Search operation failed: " + std::string(e.what()));
    }
    
    return result;
}

std::vector<SearchResult> CleANNAdapter::batch_search(const std::vector<Vector>& queries, size_t k) {
    std::vector<SearchResult> results;
    results.reserve(queries.size());
    
    for (const auto& query : queries) {
        results.push_back(search(query, k));
    }
    
    return results;
}

UpdateMetrics CleANNAdapter::get_metrics() {
    // Update throughput calculation
    if (operation_count_ > 0) {
        auto now = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::seconds>(now - start_time_);
        if (duration.count() > 0) {
            metrics_.throughput_ops_per_sec = operation_count_ / static_cast<double>(duration.count());
        }
    }
    
    // Update memory usage
    metrics_.memory_usage_bytes = get_memory_usage();
    metrics_.index_size_bytes = get_index_size();
    
    return metrics_;
}

void CleANNAdapter::reset_metrics() {
    metrics_ = UpdateMetrics();
    operation_count_ = 0;
    insert_count_ = 0;
    update_count_ = 0;
    delete_count_ = 0;
    total_insert_time_ms_ = 0.0;
    total_update_time_ms_ = 0.0;
    total_delete_time_ms_ = 0.0;
    start_time_ = std::chrono::high_resolution_clock::now();
}

size_t CleANNAdapter::get_memory_usage() const {
    if (index_) {
        // CleANN doesn't have get_memory_usage(), return estimated size
        return index_->get_num_points() * dimension_ * sizeof(float) + 
               index_->get_num_points() * max_degree_ * sizeof(uint32_t);
    }
    return 0;
}

size_t CleANNAdapter::get_index_size() const {
    if (index_) {
        // CleANN doesn't have get_index_size(), return same as memory usage
        return index_->get_num_points() * dimension_ * sizeof(float) + 
               index_->get_num_points() * max_degree_ * sizeof(uint32_t);
    }
    return 0;
}

DegreeStats CleANNAdapter::get_degree_stats() const {
    DegreeStats stats;
    if (index_) {
        size_t max_deg = 0, min_deg = 0, count_low = 0, total = 0;
        double avg_deg = 0.0;
        // const_cast needed since get_graph_degree_stats acquires a shared lock
        const_cast<diskann::Index<float, uint32_t>*>(index_.get())
            ->get_graph_degree_stats(max_deg, avg_deg, min_deg, count_low, total);
        stats.max_degree = max_deg;
        stats.avg_degree = avg_deg;
        stats.min_degree = min_deg;
        stats.count_low_degree = count_low;
        stats.total_nodes = total;
    }
    return stats;
}

void CleANNAdapter::update_metrics_after_operation(double operation_time_ms, UpdateType type) {
    operation_count_++;
    
    switch (type) {
        case UpdateType::INSERT:
            metrics_.insert_latency_ms = (metrics_.insert_latency_ms * (operation_count_ - 1) + operation_time_ms) / operation_count_;
            break;
        case UpdateType::UPDATE:
            metrics_.update_latency_ms = (metrics_.update_latency_ms * (operation_count_ - 1) + operation_time_ms) / operation_count_;
            break;
        case UpdateType::DELETE:
            metrics_.delete_latency_ms = (metrics_.delete_latency_ms * (operation_count_ - 1) + operation_time_ms) / operation_count_;
            break;
    }
}

std::vector<float> CleANNAdapter::vector_to_cleann_format(const Vector& vec) {
    return vec.data(); // Direct copy
}

long CleANNAdapter::get_distance_computations() const {
    if (!index_) return 0;
    return index_->metric_distance_computations.load();
}

void CleANNAdapter::reset_distance_computations() {
    if (index_) {
        index_->metric_distance_computations.store(0);
    }
}

// Register the adapter
REGISTER_ADAPTER("cleann", CleANNAdapter);

// Create an alias class for DiskANN registration
// CleANN is based on DiskANN and they share the same codebase (cannot coexist)
// This allows users to use --algorithm diskann and get CleANN implementation
class DiskANNAlias : public CleANNAdapter {
public:
    DiskANNAlias() : CleANNAdapter() {}
    virtual ~DiskANNAlias() = default;
    
    std::string get_algorithm_name() const override {
        return "DiskANN (CleANN-based)";
    }
};

REGISTER_ADAPTER("diskann", DiskANNAlias);

} // namespace vub