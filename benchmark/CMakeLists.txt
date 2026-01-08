# Benchmark Executable
add_executable(vector_update_benchmark
    main.cpp
    benchmark_runner.cpp
    workload_generator.cpp
    performance_analyzer.cpp
)

target_include_directories(vector_update_benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/adapters/greator
    ${CMAKE_SOURCE_DIR}/adapters/ipdiskann
    ${CMAKE_SOURCE_DIR}/adapters/lmdiskann
)

# Add algorithm include directories for header-only includes
if(TARGET greator_adapter)
    target_include_directories(vector_update_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/include)
endif()

if(TARGET ipdiskann_adapter)
    target_include_directories(vector_update_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN/include)
endif()

if(TARGET lmdiskann_adapter)
    target_include_directories(vector_update_benchmark PRIVATE
        ${CMAKE_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN/include)
endif()

target_link_libraries(vector_update_benchmark
    framework_core
    Threads::Threads
)

# Link algorithm adapters (they will be added conditionally)
# Use --whole-archive to force linking of static initialization code
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    target_link_libraries(vector_update_benchmark
        -Wl,--whole-archive
        $<TARGET_NAME_IF_EXISTS:diskann_adapter>
        $<TARGET_NAME_IF_EXISTS:cleann_adapter>
        $<TARGET_NAME_IF_EXISTS:greator_adapter>
        $<TARGET_NAME_IF_EXISTS:ipdiskann_adapter>
        $<TARGET_NAME_IF_EXISTS:lmdiskann_adapter>
        $<TARGET_NAME_IF_EXISTS:smart_diskann_adapter>
        $<TARGET_NAME_IF_EXISTS:mnru_adapter>
        $<TARGET_NAME_IF_EXISTS:wolverine_adapter>
        $<TARGET_NAME_IF_EXISTS:hnsw_adapter>
        -Wl,--no-whole-archive
    )
else()
    target_link_libraries(vector_update_benchmark
        $<TARGET_NAME_IF_EXISTS:diskann_adapter>
        $<TARGET_NAME_IF_EXISTS:cleann_adapter>
        $<TARGET_NAME_IF_EXISTS:greator_adapter>
        $<TARGET_NAME_IF_EXISTS:ipdiskann_adapter>
        $<TARGET_NAME_IF_EXISTS:lmdiskann_adapter>
        $<TARGET_NAME_IF_EXISTS:smart_diskann_adapter>
        $<TARGET_NAME_IF_EXISTS:mnru_adapter>
        $<TARGET_NAME_IF_EXISTS:wolverine_adapter>
        $<TARGET_NAME_IF_EXISTS:hnsw_adapter>
    )
endif()
