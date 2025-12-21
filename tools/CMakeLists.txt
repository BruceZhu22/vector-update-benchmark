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

# Link OpenMP for parallel ground truth computation
if(OpenMP_CXX_FOUND)
    target_link_libraries(ood_dynamic_benchmark OpenMP::OpenMP_CXX)
endif()

target_include_directories(ood_dynamic_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

set_property(TARGET ood_dynamic_benchmark PROPERTY CXX_STANDARD 17)

# GIST Dynamic Benchmark Tool (high-dimensional 960-dim vectors)
add_executable(gist_dynamic_benchmark gist_dynamic_benchmark.cpp)

target_link_libraries(gist_dynamic_benchmark 
    framework_core
)

# Add compile definitions for conditional includes
if(BUILD_CLEANN)
    target_compile_definitions(gist_dynamic_benchmark PRIVATE BUILD_CLEANN)
endif()
if(BUILD_DISKANN)
    target_compile_definitions(gist_dynamic_benchmark PRIVATE BUILD_DISKANN)
endif()

# Conditionally link adapters based on what's built
if(TARGET diskann_adapter)
    target_link_libraries(gist_dynamic_benchmark 
        -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()

if(TARGET cleann_adapter)
    target_link_libraries(gist_dynamic_benchmark 
        -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()

if(TARGET hnsw_adapter)
    target_link_libraries(gist_dynamic_benchmark 
        -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()

if(TARGET wolverine_adapter)
    target_link_libraries(gist_dynamic_benchmark 
        -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()

if(TARGET mnru_adapter)
    target_link_libraries(gist_dynamic_benchmark 
        -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(gist_dynamic_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()

# Link OpenMP for parallel ground truth computation
if(OpenMP_CXX_FOUND)
    target_link_libraries(gist_dynamic_benchmark OpenMP::OpenMP_CXX)
endif()

target_include_directories(gist_dynamic_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

set_property(TARGET gist_dynamic_benchmark PROPERTY CXX_STANDARD 17)

# Wolverine GIST Diagnostic Test
add_executable(test_wolverine_gist test_wolverine_gist.cpp)
target_include_directories(test_wolverine_gist PRIVATE ${CMAKE_SOURCE_DIR}/algorithms/wolverine)
target_link_libraries(test_wolverine_gist PRIVATE pthread)
target_compile_options(test_wolverine_gist PRIVATE -O2 -march=native)
set_property(TARGET test_wolverine_gist PROPERTY CXX_STANDARD 17)

# Fixed Recall Benchmark Tool (auto-tune ef_search for 95% target recall)
add_executable(fixed_recall_benchmark fixed_recall_benchmark.cpp)

target_link_libraries(fixed_recall_benchmark 
    framework_core
)

# Conditionally link adapters based on what's built
if(TARGET diskann_adapter)
    target_link_libraries(fixed_recall_benchmark 
        -Wl,--whole-archive diskann_adapter -Wl,--no-whole-archive)
    target_include_directories(fixed_recall_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/diskann)
endif()

if(TARGET cleann_adapter)
    target_link_libraries(fixed_recall_benchmark 
        -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(fixed_recall_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()

if(TARGET hnsw_adapter)
    target_link_libraries(fixed_recall_benchmark 
        -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(fixed_recall_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()

if(TARGET wolverine_adapter)
    target_link_libraries(fixed_recall_benchmark 
        -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(fixed_recall_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()

if(TARGET mnru_adapter)
    target_link_libraries(fixed_recall_benchmark 
        -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(fixed_recall_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()

# Link OpenMP for parallel ground truth computation
if(OpenMP_CXX_FOUND)
    target_link_libraries(fixed_recall_benchmark OpenMP::OpenMP_CXX)
endif()

target_include_directories(fixed_recall_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

set_property(TARGET fixed_recall_benchmark PROPERTY CXX_STANDARD 17)

# LAION-400M Benchmark Tool (T2I OOD and I2I in-distribution)
add_executable(laion_benchmark laion_benchmark.cpp)

target_link_libraries(laion_benchmark 
    framework_core
)

if(TARGET cleann_adapter)
    target_link_libraries(laion_benchmark 
        -Wl,--whole-archive cleann_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/cleann)
endif()

if(TARGET hnsw_adapter)
    target_link_libraries(laion_benchmark 
        -Wl,--whole-archive hnsw_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/hnsw)
endif()

if(TARGET wolverine_adapter)
    target_link_libraries(laion_benchmark 
        -Wl,--whole-archive wolverine_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/wolverine)
endif()

if(TARGET mnru_adapter)
    target_link_libraries(laion_benchmark 
        -Wl,--whole-archive mnru_adapter -Wl,--no-whole-archive)
    target_include_directories(laion_benchmark PRIVATE ${CMAKE_SOURCE_DIR}/adapters/mnru)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(laion_benchmark OpenMP::OpenMP_CXX)
endif()

target_include_directories(laion_benchmark PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

set_property(TARGET laion_benchmark PROPERTY CXX_STANDARD 17)

message(STATUS "Building SIFT1M Dynamic Benchmark tool")
message(STATUS "Building OOD Benchmark tool")
message(STATUS "Building OOD Dynamic Benchmark tool")
message(STATUS "Building GIST Dynamic Benchmark tool")
message(STATUS "Building Wolverine GIST Diagnostic tool")
message(STATUS "Building Fixed Recall Benchmark tool")
message(STATUS "Building LAION Benchmark tool")