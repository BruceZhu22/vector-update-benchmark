# Adding New Algorithms to the Vector Update Benchmark Framework

This guide explains how to add new ANN algorithms to the benchmarking framework in a plug-and-play manner.

## Overview

The framework uses an adapter pattern that allows easy integration of new algorithms through a standardized interface. Each algorithm is wrapped in an adapter class that implements the `VectorIndexAdapter` interface.

## Step-by-Step Guide

### 1. Add Algorithm as Git Submodule

First, add your algorithm's repository as a git submodule in the `algorithms/` directory:

```bash
cd vector-update-benchmark
git submodule add <algorithm-repo-url> algorithms/<algorithm-name>
git submodule update --init --recursive
```

### 2. Create Adapter Class

Create an adapter file in `adapters/<algorithm-name>_adapter.cpp` and `adapters/<algorithm-name>_adapter.hpp`:

```cpp
// adapters/my_algorithm_adapter.hpp
#pragma once

#include "vector_index_adapter.hpp"
#include "algorithms/my_algorithm/include/my_algorithm.h"

namespace vub {

class MyAlgorithmAdapter : public VectorIndexAdapter {
public:
    MyAlgorithmAdapter();
    ~MyAlgorithmAdapter() override;
    
    // Required interface methods
    std::string get_algorithm_name() const override { return "MyAlgorithm"; }
    std::string get_algorithm_version() const override { return "1.0.0"; }
    
    void set_parameters(const std::unordered_map<std::string, std::string>& params) override;
    void build_index(const Dataset& dataset) override;
    void load_index(const std::string& filename) override;
    void save_index(const std::string& filename) override;
    
    void insert_vector(const Vector& vector, size_t id) override;
    void update_vector(size_t id, const Vector& new_vector) override;
    void delete_vector(size_t id) override;
    void batch_update(const std::vector<UpdateOperation>& operations) override;
    
    SearchResult search(const Vector& query, size_t k) override;
    std::vector<SearchResult> batch_search(const std::vector<Vector>& queries, size_t k) override;
    
    UpdateMetrics get_metrics() override;
    void reset_metrics() override;
    size_t get_memory_usage() const override;
    size_t get_index_size() const override;

    // Optional: Override capability methods if needed
    bool supports_insert() const override { return true; }
    bool supports_update() const override { return true; }
    bool supports_delete() const override { return false; } // Example: no delete support
    bool supports_batch_operations() const override { return true; }

private:
    std::unique_ptr<MyAlgorithm> algorithm_instance_;
    UpdateMetrics metrics_;
    
    // Helper methods
    void update_timing_metrics(double elapsed_ms, const std::string& operation);
    Vector convert_from_algorithm_vector(const AlgorithmVector& algo_vec);
    AlgorithmVector convert_to_algorithm_vector(const Vector& vec);
};

} // namespace vub
```

### 3. Implement Adapter Methods

```cpp
// adapters/my_algorithm_adapter.cpp
#include "my_algorithm_adapter.hpp"
#include <chrono>

namespace vub {

MyAlgorithmAdapter::MyAlgorithmAdapter() 
    : algorithm_instance_(std::make_unique<MyAlgorithm>()) {
}

MyAlgorithmAdapter::~MyAlgorithmAdapter() = default;

void MyAlgorithmAdapter::set_parameters(const std::unordered_map<std::string, std::string>& params) {
    // Convert string parameters to algorithm-specific types
    for (const auto& [key, value] : params) {
        if (key == "M") {
            algorithm_instance_->set_M(std::stoi(value));
        } else if (key == "efConstruction") {
            algorithm_instance_->set_ef_construction(std::stoi(value));
        } else if (key == "efSearch") {
            algorithm_instance_->set_ef_search(std::stoi(value));
        }
        // Add more parameters as needed
    }
}

void MyAlgorithmAdapter::build_index(const Dataset& dataset) {
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Convert dataset to algorithm's format
    std::vector<AlgorithmVector> algo_vectors;
    for (size_t i = 0; i < dataset.size(); ++i) {
        algo_vectors.push_back(convert_to_algorithm_vector(dataset[i]));
    }
    
    // Build the index
    algorithm_instance_->build_index(algo_vectors);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    metrics_.build_time_sec = duration.count() / 1000.0;
}

void MyAlgorithmAdapter::insert_vector(const Vector& vector, size_t id) {
    auto operation = [&]() {
        AlgorithmVector algo_vec = convert_to_algorithm_vector(vector);
        algorithm_instance_->insert_vector(id, algo_vec);
    };
    
    double elapsed_ms = time_operation(operation);
    update_timing_metrics(elapsed_ms, "insert");
}

void MyAlgorithmAdapter::update_vector(size_t id, const Vector& new_vector) {
    auto operation = [&]() {
        AlgorithmVector algo_vec = convert_to_algorithm_vector(new_vector);
        algorithm_instance_->update_vector(id, algo_vec);
    };
    
    double elapsed_ms = time_operation(operation);
    update_timing_metrics(elapsed_ms, "update");
}

SearchResult MyAlgorithmAdapter::search(const Vector& query, size_t k) {
    auto start_time = std::chrono::high_resolution_clock::now();
    
    AlgorithmVector algo_query = convert_to_algorithm_vector(query);
    auto algo_result = algorithm_instance_->search(algo_query, k);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    
    SearchResult result;
    result.neighbors = algo_result.get_ids();
    result.distances = algo_result.get_distances();
    result.search_time_ms = duration.count() / 1000.0;
    
    return result;
}

UpdateMetrics MyAlgorithmAdapter::get_metrics() {
    // Update current memory usage
    metrics_.memory_usage_bytes = get_memory_usage();
    metrics_.index_size_bytes = get_index_size();
    
    return metrics_;
}

// Helper method implementations...
void MyAlgorithmAdapter::update_timing_metrics(double elapsed_ms, const std::string& operation) {
    if (operation == "insert") {
        metrics_.insert_latency_ms = elapsed_ms;
    } else if (operation == "update") {
        metrics_.update_latency_ms = elapsed_ms;
    } else if (operation == "delete") {
        metrics_.delete_latency_ms = elapsed_ms;
    }
    
    // Update throughput (simplified)
    metrics_.throughput_ops_per_sec = 1000.0 / elapsed_ms;
}

} // namespace vub

// Register the adapter with the factory
REGISTER_ADAPTER("my_algorithm", MyAlgorithmAdapter);
```

### 4. Update CMake Configuration

Add your algorithm to the main `CMakeLists.txt` and create a specific CMake file for it:

```cmake
# Add to main CMakeLists.txt
option(BUILD_MY_ALGORITHM "Build MyAlgorithm adapter" ON)

# In adapters/CMakeLists.txt
if(BUILD_MY_ALGORITHM)
    add_subdirectory(my_algorithm)
endif()
```

Create `adapters/my_algorithm/CMakeLists.txt`:

```cmake
# Find algorithm library
find_path(MY_ALGORITHM_INCLUDE_DIR my_algorithm.h 
    PATHS ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/my_algorithm/include
)

find_library(MY_ALGORITHM_LIBRARY my_algorithm
    PATHS ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/my_algorithm/lib
)

if(MY_ALGORITHM_INCLUDE_DIR AND MY_ALGORITHM_LIBRARY)
    # Create adapter library
    add_library(my_algorithm_adapter
        ../my_algorithm_adapter.cpp
        ../my_algorithm_adapter.hpp
    )
    
    target_include_directories(my_algorithm_adapter PRIVATE
        ${MY_ALGORITHM_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../include
    )
    
    target_link_libraries(my_algorithm_adapter
        ${MY_ALGORITHM_LIBRARY}
        Threads::Threads
    )
    
    # Add to benchmark framework
    target_link_libraries(vector_update_benchmark my_algorithm_adapter)
    
    message(STATUS "MyAlgorithm adapter will be built")
else()
    message(WARNING "MyAlgorithm not found, adapter will not be built")
endif()
```

### 5. Add Algorithm Configuration

Add your algorithm to `configs/algorithms.yaml`:

```yaml
algorithms:
  # ... existing algorithms ...
  
  - name: "my_algorithm"
    type: "my_algorithm"
    enabled: true
    description: "My custom ANN algorithm"
    parameters:
      M: "16"
      efConstruction: "200"
      efSearch: "50"
      custom_param: "custom_value"
      
    build_requirements:
      cmake_flags: ["-DBUILD_MY_ALGORITHM=ON"]
      dependencies: ["boost", "openmp"]
```

### 6. Test Your Integration

1. **Build the framework:**
   ```bash
   ./scripts/build_all.sh
   ```

2. **Create a simple test:**
   ```cpp
   // test_my_algorithm.cpp
   #include "adapters/my_algorithm_adapter.hpp"
   
   int main() {
       auto adapter = std::make_unique<vub::MyAlgorithmAdapter>();
       
       // Test basic functionality
       vub::Dataset dataset("test_data.bin");
       adapter->build_index(dataset);
       
       vub::Vector query({1.0f, 2.0f, 3.0f});
       auto result = adapter->search(query, 10);
       
       std::cout << "Found " << result.neighbors.size() << " neighbors\n";
       return 0;
   }
   ```

3. **Add to experiments configuration:**
   ```yaml
   experiments:
     - name: "test_my_algorithm"
       algorithms: ["my_algorithm"]
       datasets: ["synthetic"]
       # ... rest of configuration
   ```

### 7. Advanced Features

#### Custom Metrics
Add algorithm-specific metrics:

```cpp
UpdateMetrics MyAlgorithmAdapter::get_metrics() {
    UpdateMetrics metrics = get_base_metrics();
    
    // Add custom metrics
    metrics.add_custom_metric("index_depth", algorithm_instance_->get_index_depth());
    metrics.add_custom_metric("num_connections", algorithm_instance_->get_avg_connections());
    
    return metrics;
}
```

#### Batch Operations
Implement efficient batch operations if supported:

```cpp
void MyAlgorithmAdapter::batch_update(const std::vector<UpdateOperation>& operations) {
    if (!supports_batch_operations()) {
        // Fallback to individual operations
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
        return;
    }
    
    // Efficient batch implementation
    auto start_time = std::chrono::high_resolution_clock::now();
    algorithm_instance_->batch_update(convert_operations(operations));
    auto end_time = std::chrono::high_resolution_clock::now();
    
    // Update metrics...
}
```

## Best Practices

1. **Error Handling**: Always handle errors gracefully and provide meaningful error messages
2. **Memory Management**: Properly manage memory, especially for large datasets
3. **Thread Safety**: Ensure your adapter is thread-safe if the algorithm supports parallelism
4. **Parameter Validation**: Validate parameters and provide sensible defaults
5. **Documentation**: Document any algorithm-specific requirements or limitations
6. **Testing**: Write unit tests for your adapter

## Troubleshooting

### Common Issues

1. **Linking Errors**: Ensure all dependencies are properly linked in CMake
2. **Header Not Found**: Check include paths in CMakeLists.txt
3. **Runtime Errors**: Verify that the algorithm library is built and accessible
4. **Performance Issues**: Profile your adapter to identify bottlenecks

### Debugging Tips

1. Enable verbose output: `./scripts/build_all.sh --verbose`
2. Use debug build: `./scripts/build_all.sh -t Debug`
3. Check logs in `results/logs/`
4. Use profiling tools if enabled: `--profile` flag

## Example: Complete Integration

See the `adapters/example_algorithm/` directory for a complete working example of algorithm integration.

This framework is designed to be extensible and maintainable. If you encounter issues or need additional features, please refer to the main documentation or open an issue.