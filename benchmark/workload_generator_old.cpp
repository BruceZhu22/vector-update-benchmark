#include "benchmark_framework.hpp"
#include <iostream>
#include <random>

namespace vub {

// WorkloadGenerator implementation
WorkloadGenerator::WorkloadGenerator(const Dataset& dataset, const WorkloadConfig& config)
    : dataset_(dataset)
    , config_(config)
    , rng_(config.random_seed)
    , id_dist_(0, std::max(1UL, dataset.size()) - 1)
    , ratio_dist_(0.0, 1.0) {
    std::cout << "Initializing WorkloadGenerator" << std::endl;
}

std::vector<UpdateOperation> WorkloadGenerator::generate_updates() {
    std::cout << "Generating " << config_.num_updates << " update operations" << std::endl;
    
    std::vector<UpdateOperation> operations;
    operations.reserve(config_.num_updates);
    
    for (size_t i = 0; i < config_.num_updates; ++i) {
        double rand_val = ratio_dist_(rng_);
        UpdateType op_type;
        
        if (rand_val < config_.insert_ratio) {
            op_type = UpdateType::INSERT;
        } else if (rand_val < config_.insert_ratio + config_.update_ratio) {
            op_type = UpdateType::UPDATE;
        } else {
            op_type = UpdateType::DELETE;
        }
        
        size_t vector_id = get_random_vector_id();
        
        if (op_type == UpdateType::DELETE) {
            operations.emplace_back(op_type, vector_id);
        } else {
            Vector new_vector = generate_random_vector();
            operations.emplace_back(op_type, vector_id, new_vector);
        }
    }
    
    return operations;
}

std::vector<Vector> WorkloadGenerator::generate_queries() {
    std::cout << "Generating " << config_.num_queries << " query vectors" << std::endl;
    
    std::vector<Vector> queries;
    queries.reserve(config_.num_queries);
    
    for (size_t i = 0; i < config_.num_queries; ++i) {
        queries.push_back(generate_random_vector());
    }
    
    return queries;
}

std::vector<size_t> WorkloadGenerator::generate_ground_truth_ids() {
    std::vector<size_t> ids;
    ids.reserve(config_.num_updates);
    
    for (size_t i = 0; i < config_.num_updates; ++i) {
        ids.push_back(get_random_vector_id());
    }
    
    return ids;
}

Vector WorkloadGenerator::generate_random_vector() {
    size_t dimension = dataset_.empty() ? 128 : dataset_.dimension();
    std::vector<float> data(dimension);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    for (float& val : data) {
        val = dist(rng_);
    }
    
    return Vector(std::move(data));
}

size_t WorkloadGenerator::get_random_vector_id() {
    return id_dist_(rng_);
}

} // namespace vub
