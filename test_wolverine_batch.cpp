#include <iostream>
#include <vector>
#include <chrono>
#include <memory>
#include "adapters/wolverine/wolverine_adapter.hpp"

using namespace vub;

int main() {
    std::cout << "Testing Wolverine batch delete performance\n\n";
    
    // Create adapter
    auto adapter = std::make_unique<WolverineAdapter>();
    
    // Parameters
    std::unordered_map<std::string, std::string> params;
    params["M"] = "16";
    params["ef_construction"] = "200";
    adapter->set_parameters(params);
    
    // Test 1: Small scale (10K vectors, 1K batch delete)
    {
        std::cout << "Test 1: 10K vectors, 1K batch delete\n";
        
        // Create dummy dataset
        Dataset dataset;
        for (size_t i = 0; i < 10000; ++i) {
            Vector vec(128);
            for (size_t j = 0; j < 128; ++j) {
                vec[j] = 0.1f + i * 0.0001f;
            }
            dataset.add_vector(std::move(vec));
        }
        
        // Build index
        auto build_start = std::chrono::high_resolution_clock::now();
        adapter->build_index(dataset);
        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start).count();
        std::cout << "  Build time: " << build_time << "ms\n";
        
        // Batch delete 1K vectors
        std::vector<size_t> ids_to_delete;
        for (size_t i = 0; i < 1000; ++i) {
            ids_to_delete.push_back(i);
        }
        
        auto delete_start = std::chrono::high_resolution_clock::now();
        adapter->batch_delete(ids_to_delete);
        auto delete_end = std::chrono::high_resolution_clock::now();
        auto delete_time = std::chrono::duration_cast<std::chrono::milliseconds>(delete_end - delete_start).count();
        std::cout << "  Batch delete time: " << delete_time << "ms (1000 vectors)\n";
        std::cout << "  Delete throughput: " << (1000.0 / (delete_time / 1000.0)) << " ops/s\n\n";
    }
    
    // Test 2: Medium scale (100K vectors, 10K batch delete)
    {
        std::cout << "Test 2: 100K vectors, 10K batch delete\n";
        
        adapter = std::make_unique<WolverineAdapter>();
        adapter->set_parameters(params);
        
        // Create dummy dataset
        Dataset dataset;
        for (size_t i = 0; i < 100000; ++i) {
            Vector vec(128);
            for (size_t j = 0; j < 128; ++j) {
                vec[j] = 0.1f + i * 0.0001f;
            }
            dataset.add_vector(std::move(vec));
        }
        
        // Build index
        auto build_start = std::chrono::high_resolution_clock::now();
        adapter->build_index(dataset);
        auto build_end = std::chrono::high_resolution_clock::now();
        auto build_time = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start).count();
        std::cout << "  Build time: " << build_time << "ms\n";
        
        // Batch delete 10K vectors
        std::vector<size_t> ids_to_delete;
        for (size_t i = 0; i < 10000; ++i) {
            ids_to_delete.push_back(i);
        }
        
        auto delete_start = std::chrono::high_resolution_clock::now();
        adapter->batch_delete(ids_to_delete);
        auto delete_end = std::chrono::high_resolution_clock::now();
        auto delete_time = std::chrono::duration_cast<std::chrono::milliseconds>(delete_end - delete_start).count();
        std::cout << "  Batch delete time: " << delete_time << "ms (10000 vectors)\n";
        std::cout << "  Delete throughput: " << (10000.0 / (delete_time / 1000.0)) << " ops/s\n\n";
    }
    
    std::cout << "All tests completed!\n";
    return 0;
}
