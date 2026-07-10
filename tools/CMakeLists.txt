# Tools directory  
# Utility tools for benchmarking

# SIFT1M Dynamic Benchmark Tool
add_executable(sift1m_dynamic_benchmark sift1m_dynamic_benchmark.cpp)

target_link_libraries(sift1m_dynamic_benchmark 
    framework_core
)

# Conditionally link adapters based on what's built
# Use --whole-archive for all adapters to preserve static registration code
# Link DiskANN BEFORE CleANN to avoid symbol conflicts
if(TARGET diskann_adapter)
    target_link_libraries(sift1m_dynamic_benchmark 
        -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(sift1m_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()

if(TARGET cleann_adapter)
    target_link_libraries(sift1m_dynamic_benchmark 
        -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(sift1m_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()

if(TARGET hnsw_adapter)
    target_link_libraries(sift1m_dynamic_benchmark 
        -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(sift1m_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()

if(TARGET wolverine_adapter)
    target_link_libraries(sift1m_dynamic_benchmark 
        -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(sift1m_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()

if(TARGET mnru_adapter)
    # Force linking of all symbols from mnru_adapter to ensure registration
    target_link_libraries(sift1m_dynamic_benchmark 
        -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(sift1m_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()

if(TARGET greator_adapter)
    target_link_libraries(sift1m_dynamic_benchmark 
        -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(sift1m_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()

if(TARGET ipdiskann_adapter)
    target_link_libraries(sift1m_dynamic_benchmark 
        -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(sift1m_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()

if(TARGET lmdiskann_adapter)
    target_link_libraries(sift1m_dynamic_benchmark 
        -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(sift1m_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()

target_include_directories(sift1m_dynamic_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

# Set C++17 standard
set_property(TARGET sift1m_dynamic_benchmark PROPERTY CXX_STANDARD 17)

# Update Benchmark Tool (paper-grade insert-only / delete-only benchmarks)
add_executable(update_benchmark update_benchmark.cpp)
target_link_libraries(update_benchmark framework_core)
target_compile_options(update_benchmark PRIVATE -fopenmp)
target_link_options(update_benchmark PRIVATE -fopenmp)

if(TARGET diskann_adapter)
    target_link_libraries(update_benchmark -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(update_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()
if(TARGET cleann_adapter)
    target_link_libraries(update_benchmark -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(update_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(update_benchmark -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(update_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(update_benchmark -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(update_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(update_benchmark -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(update_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()
if(TARGET greator_adapter)
    target_link_libraries(update_benchmark -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(update_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()
if(TARGET ipdiskann_adapter)
    target_link_libraries(update_benchmark -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(update_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()
if(TARGET lmdiskann_adapter)
    target_link_libraries(update_benchmark -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(update_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()
target_include_directories(update_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET update_benchmark PROPERTY CXX_STANDARD 17)

# Memory Profile Tool (lean RSS tracking, no search/GT overhead)
add_executable(memory_profile memory_profile.cpp)
target_link_libraries(memory_profile framework_core)
target_compile_options(memory_profile PRIVATE -fopenmp)
target_link_options(memory_profile PRIVATE -fopenmp)

if(TARGET diskann_adapter)
    target_link_libraries(memory_profile -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(memory_profile PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()
if(TARGET cleann_adapter)
    target_link_libraries(memory_profile -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(memory_profile PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(memory_profile -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(memory_profile PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(memory_profile -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(memory_profile PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(memory_profile -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(memory_profile PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()
if(TARGET greator_adapter)
    target_link_libraries(memory_profile -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(memory_profile PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()
if(TARGET ipdiskann_adapter)
    target_link_libraries(memory_profile -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(memory_profile PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()
if(TARGET lmdiskann_adapter)
    target_link_libraries(memory_profile -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(memory_profile PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()
target_include_directories(memory_profile PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET memory_profile PROPERTY CXX_STANDARD 17)

# Search Comparison Tool (HNSW vs DiskANN head-to-head QPS comparison)
add_executable(search_comparison search_comparison.cpp)
target_link_libraries(search_comparison framework_core)
target_compile_options(search_comparison PRIVATE -fopenmp)
target_link_options(search_comparison PRIVATE -fopenmp)

if(TARGET diskann_adapter)
    target_link_libraries(search_comparison -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(search_comparison PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()
if(TARGET cleann_adapter)
    target_link_libraries(search_comparison -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(search_comparison PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(search_comparison -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(search_comparison PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(search_comparison -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(search_comparison PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(search_comparison -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(search_comparison PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()
if(TARGET greator_adapter)
    target_link_libraries(search_comparison -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(search_comparison PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()
if(TARGET ipdiskann_adapter)
    target_link_libraries(search_comparison -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(search_comparison PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()
if(TARGET lmdiskann_adapter)
    target_link_libraries(search_comparison -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(search_comparison PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()
target_include_directories(search_comparison PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET search_comparison PROPERTY CXX_STANDARD 17)

# HNSW vs DiskANN head-to-head test (build + insert + recall/QPS)
add_executable(hnsw_vs_diskann_test hnsw_vs_diskann_test.cpp)
target_link_libraries(hnsw_vs_diskann_test framework_core)
target_compile_options(hnsw_vs_diskann_test PRIVATE -fopenmp)
target_link_options(hnsw_vs_diskann_test PRIVATE -fopenmp)
if(TARGET diskann_adapter)
    target_link_libraries(hnsw_vs_diskann_test -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
endif()
if(TARGET cleann_adapter)
    target_link_libraries(hnsw_vs_diskann_test -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(hnsw_vs_diskann_test -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(hnsw_vs_diskann_test -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(hnsw_vs_diskann_test -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
endif()
if(TARGET greator_adapter)
    target_link_libraries(hnsw_vs_diskann_test -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
endif()
if(TARGET ipdiskann_adapter)
    target_link_libraries(hnsw_vs_diskann_test -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
endif()
if(TARGET lmdiskann_adapter)
    target_link_libraries(hnsw_vs_diskann_test -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
endif()
target_include_directories(hnsw_vs_diskann_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET hnsw_vs_diskann_test PROPERTY CXX_STANDARD 17)

# Ground truth generator tool
add_executable(generate_subset_groundtruth generate_subset_groundtruth.cpp)
set_property(TARGET generate_subset_groundtruth PROPERTY CXX_STANDARD 17)

# OOD (Out-of-Distribution) Benchmark Tool
add_executable(ood_benchmark ood_benchmark.cpp)

target_link_libraries(ood_benchmark 
    framework_core
)

# Conditionally link adapters based on what's built
if(TARGET diskann_adapter)
    target_link_libraries(ood_benchmark 
        -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()

if(TARGET cleann_adapter)
    target_link_libraries(ood_benchmark 
        -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()

if(TARGET hnsw_adapter)
    target_link_libraries(ood_benchmark 
        -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()

if(TARGET wolverine_adapter)
    target_link_libraries(ood_benchmark 
        -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()

if(TARGET mnru_adapter)
    target_link_libraries(ood_benchmark 
        -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()

# Link OpenMP for parallel ground truth computation
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(ood_benchmark OpenMP::OpenMP_CXX)
endif()

target_include_directories(ood_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

set_property(TARGET ood_benchmark PROPERTY CXX_STANDARD 17)

# OOD Dynamic Benchmark Tool (sliding window updates on OOD dataset)
add_executable(ood_dynamic_benchmark ood_dynamic_benchmark.cpp)

target_link_libraries(ood_dynamic_benchmark 
    framework_core
)

# Conditionally link adapters based on what's built
if(TARGET diskann_adapter)
    target_link_libraries(ood_dynamic_benchmark 
        -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()

if(TARGET cleann_adapter)
    target_link_libraries(ood_dynamic_benchmark 
        -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()

if(TARGET hnsw_adapter)
    target_link_libraries(ood_dynamic_benchmark 
        -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()

if(TARGET wolverine_adapter)
    target_link_libraries(ood_dynamic_benchmark 
        -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()

if(TARGET mnru_adapter)
    target_link_libraries(ood_dynamic_benchmark 
        -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()

if(TARGET greator_adapter)
    target_link_libraries(ood_dynamic_benchmark 
        -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()

if(TARGET ipdiskann_adapter)
    target_link_libraries(ood_dynamic_benchmark 
        -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()

if(TARGET lmdiskann_adapter)
    target_link_libraries(ood_dynamic_benchmark 
        -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(ood_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()

# Link OpenMP for parallel ground truth computation
if(OpenMP_CXX_FOUND)
    target_link_libraries(ood_dynamic_benchmark OpenMP::OpenMP_CXX)
endif()

target_include_directories(ood_dynamic_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

set_property(TARGET ood_dynamic_benchmark PROPERTY CXX_STANDARD 17)

# LAION-400M Benchmark Tool
add_executable(laion_benchmark laion_benchmark.cpp)
target_link_libraries(laion_benchmark framework_core)
if(TARGET diskann_adapter)
    target_link_libraries(laion_benchmark -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/diskann
        ${CMAKE_SOURCE_DIR}/algorithms/diskann/include)
    target_compile_definitions(laion_benchmark PRIVATE BUILD_DISKANN)
endif()
if(TARGET greator_adapter)
    target_link_libraries(laion_benchmark -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
    target_compile_definitions(laion_benchmark PRIVATE BUILD_GREATOR)
endif()
if(TARGET ipdiskann_adapter)
    target_link_libraries(laion_benchmark -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
    target_compile_definitions(laion_benchmark PRIVATE BUILD_IPDISKANN)
endif()
if(TARGET lmdiskann_adapter)
    target_link_libraries(laion_benchmark -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
    target_compile_definitions(laion_benchmark PRIVATE BUILD_LMDISKANN)
endif()
if(TARGET cleann_adapter)
    target_link_libraries(laion_benchmark -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
    target_compile_definitions(laion_benchmark PRIVATE BUILD_CLEANN)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(laion_benchmark -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(laion_benchmark -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(laion_benchmark -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()
target_include_directories(laion_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET laion_benchmark PROPERTY CXX_STANDARD 17)
if(OpenMP_CXX_FOUND)
    target_link_libraries(laion_benchmark OpenMP::OpenMP_CXX)
endif()

# GIST Dynamic Benchmark Tool
add_executable(gist_dynamic_benchmark gist_dynamic_benchmark.cpp)
target_link_libraries(gist_dynamic_benchmark framework_core)
if(TARGET greator_adapter)
    target_link_libraries(gist_dynamic_benchmark -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()
if(TARGET ipdiskann_adapter)
    target_link_libraries(gist_dynamic_benchmark -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()
if(TARGET lmdiskann_adapter)
    target_link_libraries(gist_dynamic_benchmark -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()
if(TARGET cleann_adapter)
    target_link_libraries(gist_dynamic_benchmark -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(gist_dynamic_benchmark -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(gist_dynamic_benchmark -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(gist_dynamic_benchmark -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()
# Link OpenMP for parallel ground truth computation
if(OpenMP_CXX_FOUND)
    target_link_libraries(gist_dynamic_benchmark OpenMP::OpenMP_CXX)
endif()
target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET gist_dynamic_benchmark PROPERTY CXX_STANDARD 17)

# Unified Dynamic Benchmark Tool (supports SIFT, GIST, LAION with fixed recall target)
add_executable(unified_dynamic_benchmark unified_dynamic_benchmark.cpp)
target_link_libraries(unified_dynamic_benchmark framework_core)
if(TARGET diskann_adapter)
    target_link_libraries(unified_dynamic_benchmark -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(unified_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/diskann
        ${CMAKE_SOURCE_DIR}/algorithms/diskann/include)
    target_compile_definitions(unified_dynamic_benchmark PRIVATE BUILD_DISKANN)
endif()
if(TARGET greator_adapter)
    target_link_libraries(unified_dynamic_benchmark -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(unified_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()
if(TARGET ipdiskann_adapter)
    target_link_libraries(unified_dynamic_benchmark -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(unified_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()
if(TARGET lmdiskann_adapter)
    target_link_libraries(unified_dynamic_benchmark -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(unified_dynamic_benchmark PRIVATE 
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()
if(TARGET cleann_adapter)
    target_link_libraries(unified_dynamic_benchmark -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(unified_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(unified_dynamic_benchmark -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(unified_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(unified_dynamic_benchmark -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(unified_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(unified_dynamic_benchmark -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(unified_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(unified_dynamic_benchmark OpenMP::OpenMP_CXX)
endif()
target_include_directories(unified_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET unified_dynamic_benchmark PROPERTY CXX_STANDARD 17)

# DEEP10M Fast Benchmark Tool (optimized GT computation)
add_executable(deep10m_fast_benchmark deep10m_fast_benchmark.cpp)
target_link_libraries(deep10m_fast_benchmark framework_core)
if(TARGET diskann_adapter)
    target_link_libraries(deep10m_fast_benchmark -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_fast_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(deep10m_fast_benchmark -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_fast_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(deep10m_fast_benchmark -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_fast_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(deep10m_fast_benchmark -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_fast_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(deep10m_fast_benchmark OpenMP::OpenMP_CXX)
endif()
target_include_directories(deep10m_fast_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET deep10m_fast_benchmark PROPERTY CXX_STANDARD 17)

# Query generator for DEEP dataset
add_executable(generate_deep_queries generate_deep_queries.cpp)
set_property(TARGET generate_deep_queries PROPERTY CXX_STANDARD 17)

# Graph Stats Benchmark Tool (lightweight - memory & degree only)
add_executable(graph_stats_benchmark graph_stats_benchmark.cpp)
target_link_libraries(graph_stats_benchmark framework_core)
if(TARGET diskann_adapter)
    target_link_libraries(graph_stats_benchmark -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(graph_stats_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()
if(TARGET cleann_adapter)
    target_link_libraries(graph_stats_benchmark -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(graph_stats_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(graph_stats_benchmark -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(graph_stats_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(graph_stats_benchmark -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(graph_stats_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(graph_stats_benchmark -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(graph_stats_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()
if(TARGET greator_adapter)
    target_link_libraries(graph_stats_benchmark -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(graph_stats_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()
if(TARGET ipdiskann_adapter)
    target_link_libraries(graph_stats_benchmark -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(graph_stats_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()
if(TARGET lmdiskann_adapter)
    target_link_libraries(graph_stats_benchmark -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(graph_stats_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()
target_include_directories(graph_stats_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET graph_stats_benchmark PROPERTY CXX_STANDARD 17)

message(STATUS "Building SIFT1M Dynamic Benchmark tool")
message(STATUS "Building OOD Benchmark tool")
message(STATUS "Building OOD Dynamic Benchmark tool")
message(STATUS "Building LAION-400M Benchmark tool")
message(STATUS "Building GIST Dynamic Benchmark tool")
message(STATUS "Building Unified Dynamic Benchmark tool")
message(STATUS "Building DEEP10M Fast Benchmark tool")
message(STATUS "Building DEEP Query Generator tool")
message(STATUS "Building Graph Stats Benchmark tool")

# DEEP10M Benchmark (comprehensive, shared GT)
add_executable(deep10m_benchmark deep10m_benchmark.cpp)
target_link_libraries(deep10m_benchmark framework_core)
if(TARGET diskann_adapter)
    target_link_libraries(deep10m_benchmark -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()
if(TARGET cleann_adapter)
    target_link_libraries(deep10m_benchmark -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()
if(TARGET hnsw_adapter)
    target_link_libraries(deep10m_benchmark -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
if(TARGET wolverine_adapter)
    target_link_libraries(deep10m_benchmark -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()
if(TARGET mnru_adapter)
    target_link_libraries(deep10m_benchmark -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()
if(TARGET greator_adapter)
    target_link_libraries(deep10m_benchmark -Wl,--whole-archive greator_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/adapters/greator
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()
if(TARGET ipdiskann_adapter)
    target_link_libraries(deep10m_benchmark -Wl,--whole-archive ipdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()
if(TARGET lmdiskann_adapter)
    target_link_libraries(deep10m_benchmark -Wl,--whole-archive lmdiskann_adapter -Wl,--no-whole-archive)
    target_include_directories(deep10m_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()
target_include_directories(deep10m_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_property(TARGET deep10m_benchmark PROPERTY CXX_STANDARD 17)
message(STATUS "Building DEEP10M Benchmark tool")

# Minimal HNSW test (debug)
add_executable(test_hnsw_minimal test_hnsw_minimal.cpp)
target_link_libraries(test_hnsw_minimal framework_core)
if(TARGET hnsw_adapter)
    target_link_libraries(test_hnsw_minimal -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(test_hnsw_minimal PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()
target_include_directories(test_hnsw_minimal PRIVATE 
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/algorithms/hnswlib)
target_link_libraries(test_hnsw_minimal OpenMP::OpenMP_CXX)
set_property(TARGET test_hnsw_minimal PROPERTY CXX_STANDARD 17)

# DiskANN Native Test (bypasses adapter framework)
# Links directly against DiskANN library for pure algorithm performance measurement
add_executable(diskann_native_test diskann_native_test.cpp)
target_compile_options(diskann_native_test PRIVATE -fopenmp -march=native -mavx2 -mfma -O3 -DNDEBUG)
target_link_options(diskann_native_test PRIVATE -fopenmp)

find_package(OpenMP REQUIRED)

# MKL setup for DiskANN
find_library(MKL_RT mkl_rt HINTS /usr/lib/x86_64-linux-gnu /opt/intel/mkl/lib/intel64)

if(BUILD_DISKANN)
    # Original DiskANN (3-template-param API)
    set(DISKANN_ROOT ${CMAKE_SOURCE_DIR}/algorithms/diskann)
    target_include_directories(diskann_native_test PRIVATE ${DISKANN_ROOT}/include)
    target_compile_definitions(diskann_native_test PRIVATE BUILD_DISKANN USE_AVX2 MKLL_ILP64)
    target_link_libraries(diskann_native_test 
        ${DISKANN_ROOT}/build/src/libdiskann.a
        OpenMP::OpenMP_CXX
        aio
        mkl_intel_lp64 mkl_gnu_thread mkl_core gomp pthread m dl
    )
    message(STATUS "DiskANN native test: linking original DiskANN")
elseif(BUILD_GREATOR)
    set(GREATOR_ROOT ${CMAKE_SOURCE_DIR}/algorithms/Greator)
    target_include_directories(diskann_native_test PRIVATE ${GREATOR_ROOT}/include)
    target_compile_definitions(diskann_native_test PRIVATE BUILD_GREATOR USE_AVX2)
    if(MKL_RT)
        target_link_libraries(diskann_native_test 
            ${GREATOR_ROOT}/build/src/libdiskann.a
            OpenMP::OpenMP_CXX aio ${MKL_RT} pthread m dl)
    else()
        target_link_libraries(diskann_native_test 
            ${GREATOR_ROOT}/build/src/libdiskann.a
            OpenMP::OpenMP_CXX aio pthread m dl)
    endif()
    find_library(TBB_LIB tbb)
    if(TBB_LIB)
        target_link_libraries(diskann_native_test ${TBB_LIB})
    endif()
    message(STATUS "DiskANN native test: linking Greator")
elseif(BUILD_IPDISKANN)
    set(IPDISKANN_ROOT ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN)
    target_include_directories(diskann_native_test PRIVATE ${IPDISKANN_ROOT}/include)
    target_compile_definitions(diskann_native_test PRIVATE BUILD_IPDISKANN USE_AVX2)
    if(MKL_RT)
        target_link_libraries(diskann_native_test 
            ${IPDISKANN_ROOT}/build/src/libdiskann.a
            OpenMP::OpenMP_CXX aio ${MKL_RT} pthread m dl)
    else()
        target_link_libraries(diskann_native_test 
            ${IPDISKANN_ROOT}/build/src/libdiskann.a
            OpenMP::OpenMP_CXX aio pthread m dl)
    endif()
    find_library(TBB_LIB2 tbb)
    if(TBB_LIB2)
        target_link_libraries(diskann_native_test ${TBB_LIB2})
    endif()
    message(STATUS "DiskANN native test: linking IP-DiskANN")
elseif(BUILD_LMDISKANN)
    set(LMDISKANN_ROOT ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN)
    target_include_directories(diskann_native_test PRIVATE ${LMDISKANN_ROOT}/include)
    target_compile_definitions(diskann_native_test PRIVATE BUILD_LMDISKANN USE_AVX2)
    if(MKL_RT)
        target_link_libraries(diskann_native_test 
            ${LMDISKANN_ROOT}/build/src/libdiskann.a
            OpenMP::OpenMP_CXX aio ${MKL_RT} pthread m dl)
    else()
        target_link_libraries(diskann_native_test 
            ${LMDISKANN_ROOT}/build/src/libdiskann.a
            OpenMP::OpenMP_CXX aio pthread m dl)
    endif()
    find_library(TBB_LIB3 tbb)
    if(TBB_LIB3)
        target_link_libraries(diskann_native_test ${TBB_LIB3})
    endif()
    message(STATUS "DiskANN native test: linking LM-DiskANN")
else()
    message(WARNING "DiskANN native test: no DiskANN variant selected, test will not have any DiskANN code")
    target_link_libraries(diskann_native_test OpenMP::OpenMP_CXX pthread m)
endif()

set_property(TARGET diskann_native_test PROPERTY CXX_STANDARD 17)