# Benchmark Executable
add_executable(vector_update_benchmark
    main.cpp
    benchmark_runner.cpp
    workload_generator.cpp
    performance_analyzer.cpp
)

target_include_directories(vector_update_benchmark PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_link_libraries(vector_update_benchmark
    framework_core
    Threads::Threads
)

# Link algorithm adapters (they will be added conditionally)
target_link_libraries(vector_update_benchmark
    $<TARGET_NAME_IF_EXISTS:diskann_adapter>
    $<TARGET_NAME_IF_EXISTS:mnru_adapter>
    $<TARGET_NAME_IF_EXISTS:wolverine_adapter>
)
