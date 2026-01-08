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

message(STATUS "Building SIFT1M Dynamic Benchmark tool")
message(STATUS "Building OOD Benchmark tool")
message(STATUS "Building OOD Dynamic Benchmark tool")
message(STATUS "Building LAION-400M Benchmark tool")
message(STATUS "Building GIST Dynamic Benchmark tool")
message(STATUS "Building Unified Dynamic Benchmark tool")