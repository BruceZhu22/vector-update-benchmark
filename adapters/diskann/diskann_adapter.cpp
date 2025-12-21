#include "diskann_adapter.hpp"
#include <iostream>
#include <fstream>
#include <memory>

namespace vub {

DiskANNAdapter::DiskANNAdapter() 
    : dimension_(0)
    , max_points_(1000000)
    , build_R_(64)
    , build_L_(100)
    , search_L_(100)
    , alpha_(1.2f)
    , operation_count_(0) {
    reset_metrics();
}

DiskANNAdapter::~DiskANNAdapter() {
    // Cleanup handled by smart pointers
}

void DiskANNAdapter::set_parameters(const std::unordered_map<std::string, std::string>& params) {
    for (const auto& param : params) {
        if (param.first == "max_points") {
            max_points_ = std::stoull(param.second);
        } else if (param.first == "build_R") {
            build_R_ = std::stoull(param.second);
        } else if (param.first == "build_L") {
            build_L_ = std::stoull(param.second);
        } else if (param.first == "search_L") {
            search_L_ = std::stoull(param.second);
        } else if (param.first == "alpha") {
            alpha_ = std::stof(param.second);
        }
    }
}

void DiskANNAdapter::initialize_index() {
    if (!index_ && dimension_ > 0) {
        try {
            // DiskANN uses 2-parameter constructor: (L, R)
            diskann::IndexWriteParametersBuilder wp_builder(
                static_cast<uint32_t>(build_L_),     // search_list_size (L)
                static_cast<uint32_t>(build_R_)      // max_degree (R)
            );
            wp_builder.with_alpha(alpha_)
                     .with_saturate_graph(false)
                     .with_max_occlusion_size(500)
                     .with_num_threads(4);
            
            auto wp = wp_builder.build();
            auto wp_ptr = std::make_shared<diskann::IndexWriteParameters>(wp);

            auto sp_ptr = std::make_shared<diskann::IndexSearchParams>(
                static_cast<uint32_t>(search_L_),
                4  // num_search_threads
            );

            // Create dynamic index with tags enabled (like CleANN)
            index_ = std::make_unique<diskann::Index<float, uint32_t>>(
                diskann::Metric::L2,
                dimension_,
                max_points_,
                wp_ptr,
                sp_ptr,
                0,      // num_frozen_pts
                true,   // dynamic_index
                true,   // enable_tags (required for proper build)
                false   // concurrent_consolidate
            );

            // Enable delete operations
            index_->enable_delete();
        } catch (const std::exception& e) {
            throw std::runtime_error("Failed to initialize DiskANN index: " + std::string(e.what()));
        }
    }
}

void DiskANNAdapter::build_index(const Dataset& dataset) {
    if (dataset.empty()) {
        throw std::runtime_error("Cannot build index from empty dataset");
    }
    
    dimension_ = dataset.dimension();
    
    // Auto-adjust parameters based on dataset size
    size_t dataset_size = dataset.size();
    
    if (dataset_size <= 10000) {
        // Very small dataset: use parameters matching CleANN success
        max_points_ = dataset_size + 5000;
        build_R_ = 32;     // R = 32 (same as CleANN)
        build_L_ = 100;    // L = 100, ensure L >= k
        alpha_ = 1.2f;     // alpha = 1.2 (same as CleANN)
        std::cout << "DiskANN: Auto-adjusted parameters for small dataset (" << dataset_size << " vectors)\n";
        std::cout << "  - max_points: " << max_points_ << "\n";
        std::cout << "  - build_R: " << build_R_ << "\n";
        std::cout << "  - build_L: " << build_L_ << "\n";
        std::cout << "  - alpha: " << alpha_ << "\n";
    } else if (dataset_size < 50000) {
        // Small dataset: use smaller parameters
        max_points_ = dataset_size * 2;
        build_R_ = 32;
        build_L_ = 50;
        alpha_ = 1.2f;
    } else if (dataset_size < 200000) {
        // Medium dataset
        max_points_ = dataset_size * 2;
        build_R_ = 48;
        build_L_ = 75;
        alpha_ = 1.2f;
    }
    
    initialize_index();
    
    auto build_start = std::chrono::high_resolution_clock::now();
    
    try {
        // Prepare data in continuous memory layout for batch build
        std::vector<float> data_flat;
        std::vector<uint32_t> tags;
        data_flat.reserve(dataset.size() * dimension_);
        tags.reserve(dataset.size());
        
        for (size_t i = 0; i < dataset.size(); ++i) {
            const auto& vec_data = dataset[i].data();
            data_flat.insert(data_flat.end(), vec_data.begin(), vec_data.end());
            tags.push_back(static_cast<uint32_t>(i)); // Tags match vector IDs (0-based)
        }
        
        // Build the index using batch build
        std::cout << "DiskANN: Calling build with " << dataset.size() << " points..." << std::endl;
        index_->build(data_flat.data(), dataset.size(), tags);
        std::cout << "DiskANN: build() completed, checking index..." << std::endl;
        
        // Verify build succeeded
        size_t num_points = index_->get_num_points();
        std::cout << "DiskANN: Index has " << num_points << " points after build" << std::endl;
        if (num_points == 0) {
            throw std::runtime_error("Build failed: index has 0 points!");
        }
        
        auto build_end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        
        metrics_.build_time_sec = duration.count() / 1000.0;
        std::cout << "DiskANN: Build completed successfully in " << metrics_.build_time_sec << "s" << std::endl;
        
    } catch (const std::exception& e) {
        std::cout << "DiskANN: Build exception: " << e.what() << std::endl;
        throw std::runtime_error("DiskANN build failed: " + std::string(e.what()));
    }
}

void DiskANNAdapter::load_index(const std::string& filename) {
    try {
        if (index_) {
            // DiskANN load requires num_threads and search_l parameters
            uint32_t threads = 1;
#ifdef _OPENMP
            threads = omp_get_max_threads();
#endif
            index_->load(filename.c_str(), threads, static_cast<uint32_t>(search_L_));
        } else {
            throw std::runtime_error("Index not initialized");
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("DiskANN load failed: " + std::string(e.what()));
    }
}

void DiskANNAdapter::save_index(const std::string& filename) {
    try {
        if (index_) {
            index_->save(filename.c_str());
        } else {
            throw std::runtime_error("Index not built");
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("DiskANN save failed: " + std::string(e.what()));
    }
}

void DiskANNAdapter::insert_vector(const Vector& vector, size_t id) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        auto data = vector_to_diskann_format(vector);
        // For DiskANN, we need to use the streaming insert API
        index_->insert_point(data.data(), static_cast<uint32_t>(id));
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::INSERT);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Insert operation failed: " + std::string(e.what()));
    }
}

void DiskANNAdapter::update_vector(size_t id, const Vector& new_vector) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // For DiskANN, update is delete + insert
        index_->lazy_delete(static_cast<uint32_t>(id));
        auto data = vector_to_diskann_format(new_vector);
        index_->insert_point(data.data(), static_cast<uint32_t>(id));
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::UPDATE);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Update operation failed: " + std::string(e.what()));
    }
}

void DiskANNAdapter::delete_vector(size_t id) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // DiskANN delete operation
        index_->lazy_delete(static_cast<uint32_t>(id));
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::DELETE);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Delete operation failed: " + std::string(e.what()));
    }
}

void DiskANNAdapter::batch_update(const std::vector<UpdateOperation>& operations) {
    // Collect delete IDs for batch consolidation
    std::vector<size_t> delete_ids;
    
    for (const auto& op : operations) {
        switch (op.type) {
            case UpdateType::INSERT:
                insert_vector(op.new_vector, op.vector_id);
                break;
            case UpdateType::UPDATE:
                update_vector(op.vector_id, op.new_vector);
                break;
            case UpdateType::DELETE:
                // Just mark as deleted, we'll consolidate at the end
                if (index_) {
                    index_->lazy_delete(static_cast<uint32_t>(op.vector_id));
                    delete_ids.push_back(op.vector_id);
                }
                break;
        }
    }
    
    // =====================================================================
    // CRITICAL: Call consolidate_deletes to repair graph after deletions
    // Without this, deleted nodes remain in the graph and recall drops!
    // =====================================================================
    if (!delete_ids.empty() && index_) {
        try {
            // Create parameters for consolidation
            diskann::IndexWriteParametersBuilder wp_builder(
                static_cast<uint32_t>(search_L_),    // search_list_size (L)
                static_cast<uint32_t>(search_L_),    // insert_list_size
                static_cast<uint32_t>(build_R_),     // max_degree (R)
                10, 30, 60, 80,  // bridge parameters (not used for consolidate)
                0.1f,  // bridge_prob
                static_cast<uint32_t>(build_R_ * 0.75)  // cleaning_threshold
            );
            wp_builder.with_alpha(alpha_)
                     .with_saturate_graph(false)
                     .with_max_occlusion_size(500)
                     .with_num_threads(4);
            auto wp = wp_builder.build();
            
            // Consolidate deletes - this repairs the graph by reconnecting neighbors
            auto report = index_->consolidate_deletes(wp);
            if (report._status != diskann::consolidation_report::status_code::SUCCESS) {
                std::cerr << "Warning: consolidate_deletes returned non-success status" << std::endl;
            }
        } catch (const std::exception& e) {
            std::cerr << "Warning: consolidate_deletes failed: " << e.what() << std::endl;
        }
    }
}

void DiskANNAdapter::batch_delete(const std::vector<size_t>& ids) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // First, mark all vectors as deleted
        for (size_t id : ids) {
            index_->lazy_delete(static_cast<uint32_t>(id));
        }
        
        // =====================================================================
        // CRITICAL: Call consolidate_deletes to repair graph after deletions
        // Without this, deleted nodes remain in the graph and recall drops!
        // =====================================================================
        // Create parameters for consolidation
        diskann::IndexWriteParametersBuilder wp_builder(
            static_cast<uint32_t>(search_L_),    // search_list_size (L)
            static_cast<uint32_t>(search_L_),    // insert_list_size
            static_cast<uint32_t>(build_R_),     // max_degree (R)
            10, 30, 60, 80,  // bridge parameters (not used for consolidate)
            0.1f,  // bridge_prob
            static_cast<uint32_t>(build_R_ * 0.75)  // cleaning_threshold
        );
        wp_builder.with_alpha(alpha_)
                 .with_saturate_graph(false)
                 .with_max_occlusion_size(500)
                 .with_num_threads(4);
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

SearchResult DiskANNAdapter::search(const Vector& query, size_t k) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    SearchResult result;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        auto query_data = vector_to_diskann_format(query);
        
        // Prepare result containers
        std::vector<uint32_t> indices(k);
        std::vector<float> distances(k);
        
        // Perform search
        index_->search(query_data.data(), k, search_L_, indices.data(), distances.data());
        
        // Convert results
        result.neighbors.reserve(k);
        result.distances.reserve(k);
        
        for (size_t i = 0; i < k; ++i) {
            result.neighbors.push_back(static_cast<size_t>(indices[i]));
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

std::vector<SearchResult> DiskANNAdapter::batch_search(const std::vector<Vector>& queries, size_t k) {
    std::vector<SearchResult> results;
    results.reserve(queries.size());
    
    for (const auto& query : queries) {
        results.push_back(search(query, k));
    }
    
    return results;
}

UpdateMetrics DiskANNAdapter::get_metrics() {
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

void DiskANNAdapter::reset_metrics() {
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

size_t DiskANNAdapter::get_memory_usage() const {
    // Approximate memory usage calculation
    if (index_) {
        // Use DiskANN estimate helper
        size_t num_pts = index_->get_num_points();
        return static_cast<size_t>(diskann::estimate_ram_usage(num_pts, static_cast<uint32_t>(dimension_), sizeof(float), static_cast<uint32_t>(build_R_)));
    }
    return 0;
}

size_t DiskANNAdapter::get_index_size() const {
    if (index_) return index_->get_num_points();
    return 0;
}

void DiskANNAdapter::update_metrics_after_operation(double operation_time_ms, UpdateType type) {
    operation_count_++;
    
    switch (type) {
        case UpdateType::INSERT:
            total_insert_time_ms_ += operation_time_ms;
            insert_count_++;
            metrics_.insert_latency_ms = total_insert_time_ms_ / insert_count_;
            break;
        case UpdateType::UPDATE:
            total_update_time_ms_ += operation_time_ms;
            update_count_++;
            metrics_.update_latency_ms = total_update_time_ms_ / update_count_;
            break;
        case UpdateType::DELETE:
            total_delete_time_ms_ += operation_time_ms;
            delete_count_++;
            metrics_.delete_latency_ms = total_delete_time_ms_ / delete_count_;
            break;
    }
}

std::vector<float> DiskANNAdapter::vector_to_diskann_format(const Vector& vec) {
    return vec.data(); // Direct copy for now
}

// NOTE: DiskANN and CleANN share the same codebase and cannot be linked together
// due to symbol conflicts. CleANN is an improved concurrent version of DiskANN.
// We register CleANN implementation under the "diskann" name to avoid conflicts
// while providing the same DiskANN-based functionality.
//
// If you need the original DiskANN implementation, please disable CleANN in CMake
// and rebuild. For most use cases, CleANN (which is based on DiskANN) is recommended.

// DO NOT register DiskANNAdapter - it conflicts with CleANN
// REGISTER_ADAPTER("diskann", DiskANNAdapter);

} // namespace vub