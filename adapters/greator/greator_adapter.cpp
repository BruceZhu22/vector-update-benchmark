#include "greator_adapter.hpp"
#include <iostream>
#include <fstream>

namespace vub {

GreatorAdapter::GreatorAdapter() 
    : dimension_(0)
    , max_points_(1000000)
    , build_L_(200)      // Match HNSW ef_construction=200
    , search_L_(100)     // Will be tuned by benchmark
    , max_degree_(48)    // Optimal connectivity for search efficiency
    , alpha_(1.2f)
    , enable_tags_(true)
    , support_eager_delete_(false)
    , num_threads_(96)
    , use_topo_(true)  // Enable Greator's topology-aware strategy by default
    , operation_count_(0) {
    reset_metrics();
}

GreatorAdapter::~GreatorAdapter() {
    // Cleanup handled by smart pointers
}

void GreatorAdapter::set_parameters(const std::unordered_map<std::string, std::string>& params) {
    for (const auto& param : params) {
        if (param.first == "max_points") {
            max_points_ = std::stoull(param.second);
        } else if (param.first == "ef_search" || param.first == "search_L") {
            search_L_ = std::stoull(param.second);
        } else if (param.first == "L" || param.first == "build_L") {
            build_L_ = std::stoull(param.second);
        } else if (param.first == "max_degree" || param.first == "R") {
            max_degree_ = std::stoull(param.second);
        } else if (param.first == "alpha") {
            alpha_ = std::stof(param.second);
        } else if (param.first == "enable_tags") {
            enable_tags_ = param.second == "true";
        } else if (param.first == "support_eager_delete") {
            support_eager_delete_ = param.second == "true";
        } else if (param.first == "num_threads" || param.first == "threads") {
            num_threads_ = std::stoull(param.second);
        } else if (param.first == "metric" || param.first == "metric_type") {
            metric_type_ = param.second;
        } else if (param.first == "use_topo" || param.first == "topology_aware") {
            use_topo_ = param.second == "true" || param.second == "1" || param.second == "2";
        } else if (param.first == "tight_alloc") {
            tight_alloc_ = (param.second == "true" || param.second == "1");
        }
    }
}

void GreatorAdapter::ensure_scratch_buffers(size_t L) {
    if (scratch_L_ < L) {
        scratch_indices_.resize(L);
        scratch_distances_.resize(L);
        scratch_L_ = L;
    }
}

void GreatorAdapter::initialize_index() {
    if (!index_ && dimension_ > 0) {
        try {
            // Determine metric type
            diskann::Metric metric = diskann::Metric::L2;
            if (metric_type_ == "IP" || metric_type_ == "ip" || 
                metric_type_ == "MIPS" || metric_type_ == "mips" || 
                metric_type_ == "inner_product" || metric_type_ == "INNER_PRODUCT") {
                metric = diskann::Metric::INNER_PRODUCT;
                std::cout << "Greator: Using Inner Product (MIPS) distance" << std::endl;
            } else {
                std::cout << "Greator: Using L2 distance" << std::endl;
            }
            
            // Create the index with dynamic indexing enabled
            // Greator is based on FreshDiskANN with topology-aware updates
            index_ = std::make_unique<diskann::Index<float, uint32_t>>(
                metric, 
                dimension_, 
                max_points_,
                true,                    // dynamic_index - enable for updates
                false,                   // save_index_in_one_file
                enable_tags_,            // enable_tags
                support_eager_delete_    // support_eager_delete
            );
            
            // NOTE: Do NOT call enable_delete() here - it must be called AFTER build()
            // so that _nd is set correctly and _empty_slots is populated properly.
            // enable_delete() is called at the end of build_index().
            
            std::cout << "Greator: Index initialized with dimension=" << dimension_ 
                      << ", max_points=" << max_points_ 
                      << ", R=" << max_degree_ 
                      << ", build_L=" << build_L_
                      << ", search_L=" << search_L_
                      << ", use_topo=" << use_topo_ << std::endl;
                      
        } catch (const std::exception& e) {
            throw std::runtime_error("Failed to initialize Greator index: " + std::string(e.what()));
        }
    }
}

void GreatorAdapter::build_index(const Dataset& dataset) {
    if (dataset.empty()) {
        throw std::runtime_error("Cannot build index from empty dataset");
    }
    
    dimension_ = dataset.dimension();
    
    // Auto-adjust parameters based on dataset size
    // Use std::max to respect user-configured max_points (e.g. from benchmark)
    size_t dataset_size = dataset.size();
    if (tight_alloc_) {
        max_points_ = std::max(max_points_, dataset_size + 1000);
    } else if (dataset_size <= 10000) {
        max_points_ = std::max(max_points_, dataset_size + 5000);
        build_L_ = 200;
        max_degree_ = 48;     // Optimal R for search/build tradeoff
        std::cout << "Greator: Auto-adjusted for small dataset (" << dataset_size << " vectors), max_points=" << max_points_ << "\n";
    } else if (dataset_size < 100000) {
        max_points_ = std::max(max_points_, dataset_size * 2);
        build_L_ = 200;
        max_degree_ = 48;     // Optimal R for search/build tradeoff
    } else {
        if (max_points_ <= dataset_size) {
            max_points_ = static_cast<size_t>(dataset_size * 1.5);
        }
        build_L_ = 200;
        max_degree_ = 48;     // Optimal R for search/build tradeoff
        std::cout << "Greator: Using max_points=" << max_points_ << " for " << dataset_size << " vectors\n";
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
            tags.push_back(static_cast<uint32_t>(i));
        }
        
        // Build parameters - Greator requires R, L, C, alpha, num_threads, saturate_graph, num_rnds
        diskann::Parameters params;
        params.Set<unsigned>("R", static_cast<unsigned>(max_degree_));
        params.Set<unsigned>("L", static_cast<unsigned>(build_L_));
        params.Set<unsigned>("C", static_cast<unsigned>(max_degree_));  // C = maxc, typically same as R
        params.Set<float>("alpha", alpha_);
        params.Set<unsigned>("num_threads", static_cast<unsigned>(num_threads_));
        params.Set<bool>("saturate_graph", false);  // Don't saturate graph for faster build
        params.Set<unsigned>("num_rnds", 2);        // Number of index build rounds
        
        // Build the index directly from memory - no disk I/O!
        std::cout << "Greator: Building index from memory (R=" << max_degree_ << ", L=" << build_L_ << ")..." << std::endl;
        index_->build_from_data(data_flat.data(), dataset.size(), dimension_, params, tags);
        
        // Enable delete operations AFTER build, so _nd is set correctly
        // and _empty_slots will be properly populated with slots from _nd to max_points-1
        index_->enable_delete();
        
        auto build_end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start);
        
        metrics_.build_time_sec = duration.count() / 1000.0;
        std::cout << "Greator: Index built in " << metrics_.build_time_sec << " seconds" << std::endl;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Greator build failed: " + std::string(e.what()));
    }
}

void GreatorAdapter::load_index(const std::string& filename) {
    try {
        if (index_) {
            index_->load(filename.c_str());
        } else {
            throw std::runtime_error("Index not initialized");
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("Greator load failed: " + std::string(e.what()));
    }
}

void GreatorAdapter::save_index(const std::string& filename) {
    try {
        if (index_) {
            index_->save(filename.c_str());
        } else {
            throw std::runtime_error("Index not built");
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("Greator save failed: " + std::string(e.what()));
    }
}

void GreatorAdapter::insert_vector(const Vector& vector, size_t id) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        auto data = vector_to_format(vector);
        
        // Create parameters for insert - Greator uses unsigned type
        diskann::Parameters params;
        params.Set<unsigned>("R", static_cast<unsigned>(max_degree_));
        params.Set<unsigned>("L", static_cast<unsigned>(build_L_));
        params.Set<unsigned>("C", static_cast<unsigned>(max_degree_));
        params.Set<float>("alpha", alpha_);
        
        index_->insert_point(data.data(), params, static_cast<uint32_t>(id));
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::INSERT);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Insert operation failed: " + std::string(e.what()));
    }
}

void GreatorAdapter::update_vector(size_t id, const Vector& new_vector) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // Update = delete + insert (with topology-aware reconnection in Greator)
        index_->lazy_delete(static_cast<uint32_t>(id));
        
        auto data = vector_to_format(new_vector);
        
        // Create parameters for insert - Greator uses unsigned type
        diskann::Parameters params;
        params.Set<unsigned>("R", static_cast<unsigned>(max_degree_));
        params.Set<unsigned>("L", static_cast<unsigned>(build_L_));
        params.Set<unsigned>("C", static_cast<unsigned>(max_degree_));
        params.Set<float>("alpha", alpha_);
        
        index_->insert_point(data.data(), params, static_cast<uint32_t>(id));
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::UPDATE);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Update operation failed: " + std::string(e.what()));
    }
}

void GreatorAdapter::delete_vector(size_t id) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        index_->lazy_delete(static_cast<uint32_t>(id));
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        update_metrics_after_operation(operation_time_ms, UpdateType::DELETE);
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Delete operation failed: " + std::string(e.what()));
    }
}

void GreatorAdapter::batch_delete(const std::vector<size_t>& ids) {
    if (!index_) {
        throw std::runtime_error("Index not initialized");
    }
    if (ids.empty()) return;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    try {
        // Convert to tags
        tsl::robin_set<uint32_t> tags_set;
        for (size_t id : ids) {
            tags_set.insert(static_cast<uint32_t>(id));
        }
        
        std::vector<uint32_t> failed_tags;
        index_->lazy_delete(tags_set, failed_tags);
        
        if (!failed_tags.empty()) {
            std::cerr << "Warning: " << failed_tags.size() << " deletions failed" << std::endl;
        }
        
        // *** GREATOR KEY DIFFERENCE ***
        // NO consolidation, NO compact_data - topology-aware local repair during
        // insert handles graph quality. Deleted nodes are skipped in search via
        // tag lookup. This gives Greator the fastest delete throughput.
        // Contrast: IP-DiskANN consolidates immediately, LM-DiskANN defers to threshold.
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        double operation_time_ms = duration.count() / 1000.0;
        
        // Track as multiple delete operations
        for (size_t i = 0; i < ids.size(); ++i) {
            update_metrics_after_operation(operation_time_ms / ids.size(), UpdateType::DELETE);
        }
        
    } catch (const std::exception& e) {
        throw std::runtime_error("Batch delete operation failed: " + std::string(e.what()));
    }
}

void GreatorAdapter::batch_update(const std::vector<UpdateOperation>& operations) {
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

SearchResult GreatorAdapter::search(const Vector& query, size_t k) {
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
        const float* query_data = query.raw_data();
        
        // Thread-local scratch buffers for thread-safe parallel search
        thread_local std::vector<uint32_t> tl_scratch_indices;
        thread_local std::vector<float> tl_scratch_distances;
        if (tl_scratch_indices.size() < search_L_) {
            tl_scratch_indices.resize(search_L_);
            tl_scratch_distances.resize(search_L_);
        }
        
        // Prepare result containers
        std::vector<uint32_t> tags(k);
        std::vector<float> distances(k);
        
        // Use fast search path with thread-local scratch buffers
        size_t num_results = index_->search_with_tags_fast(
            query_data, k, static_cast<uint32_t>(search_L_), 
            tags.data(), distances.data(),
            tl_scratch_indices.data(), tl_scratch_distances.data());
        
        // Convert results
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

std::vector<SearchResult> GreatorAdapter::batch_search(const std::vector<Vector>& queries, size_t k) {
    std::vector<SearchResult> results;
    results.reserve(queries.size());
    
    for (const auto& query : queries) {
        results.push_back(search(query, k));
    }
    
    return results;
}

UpdateMetrics GreatorAdapter::get_metrics() {
    if (operation_count_ > 0) {
        auto now = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::seconds>(now - start_time_);
        if (duration.count() > 0) {
            metrics_.throughput_ops_per_sec = operation_count_ / static_cast<double>(duration.count());
        }
    }
    
    metrics_.memory_usage_bytes = get_memory_usage();
    metrics_.index_size_bytes = get_index_size();
    
    return metrics_;
}

void GreatorAdapter::reset_metrics() {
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

size_t GreatorAdapter::get_memory_usage() const {
    if (index_) {
        return index_->get_num_points() * dimension_ * sizeof(float) + 
               index_->get_num_points() * max_degree_ * sizeof(uint32_t);
    }
    return 0;
}

size_t GreatorAdapter::get_index_size() const {
    if (index_) {
        return index_->get_num_points() * dimension_ * sizeof(float) + 
               index_->get_num_points() * max_degree_ * sizeof(uint32_t);
    }
    return 0;
}

DegreeStats GreatorAdapter::get_degree_stats() const {
    DegreeStats stats;
    if (!index_) return stats;
    
    const auto* graph = index_->get_graph();
    if (!graph || graph->empty()) return stats;
    
    size_t num_points = index_->get_num_points();
    if (num_points == 0) return stats;
    
    stats.total_nodes = num_points;
    stats.max_degree = 0;
    stats.min_degree = SIZE_MAX;
    size_t total_degree = 0;
    stats.count_low_degree = 0;
    
    for (size_t i = 0; i < num_points && i < graph->size(); i++) {
        size_t degree = (*graph)[i].size();
        total_degree += degree;
        if (degree > stats.max_degree) stats.max_degree = degree;
        if (degree < stats.min_degree) stats.min_degree = degree;
        if (degree < 2) stats.count_low_degree++;
    }
    
    stats.avg_degree = static_cast<double>(total_degree) / stats.total_nodes;
    return stats;
}

void GreatorAdapter::update_metrics_after_operation(double operation_time_ms, UpdateType type) {
    operation_count_++;
    
    switch (type) {
        case UpdateType::INSERT:
            insert_count_++;
            total_insert_time_ms_ += operation_time_ms;
            metrics_.insert_latency_ms = total_insert_time_ms_ / insert_count_;
            break;
        case UpdateType::UPDATE:
            update_count_++;
            total_update_time_ms_ += operation_time_ms;
            metrics_.update_latency_ms = total_update_time_ms_ / update_count_;
            break;
        case UpdateType::DELETE:
            delete_count_++;
            total_delete_time_ms_ += operation_time_ms;
            metrics_.delete_latency_ms = total_delete_time_ms_ / delete_count_;
            break;
    }
}

std::vector<float> GreatorAdapter::vector_to_format(const Vector& vec) {
    return vec.data();
}

long GreatorAdapter::get_distance_computations() const {
    return diskann::get_distance_computations();
}

void GreatorAdapter::reset_distance_computations() {
    diskann::reset_distance_computations();
}

// Register the adapter
REGISTER_ADAPTER("greator", GreatorAdapter);

} // namespace vub

