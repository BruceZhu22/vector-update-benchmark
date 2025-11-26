cmake_minimum_required(VERSION 3.15)

project(VectorUpdateBenchmark 
    VERSION 1.0.0
    DESCRIPTION "Vector Update Performance Benchmark Framework"
    LANGUAGES CXX
)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra")

# Find required packages
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)

# Try to find MKL
find_path(MKL_INCLUDE_DIR mkl.h PATHS /opt/intel/mkl/include /usr/include/mkl)
find_library(MKL_LIBRARIES mkl_rt PATHS /opt/intel/mkl/lib /usr/lib/x86_64-linux-gnu)

if(MKL_INCLUDE_DIR AND MKL_LIBRARIES)
    message(STATUS "Found MKL: ${MKL_INCLUDE_DIR}")
    set(HAVE_MKL TRUE)
else()
    message(WARNING "MKL not found, some algorithms may not build")
    set(HAVE_MKL FALSE)
endif()

# Options for algorithm compilation
option(BUILD_DISKANN "Build DiskANN adapter" OFF)
option(BUILD_FRESH_DISKANN "Build FreshDISKANN adapter" OFF) 
option(BUILD_CLEANN "Build CleANN adapter" ON)
option(BUILD_HNSW "Build HNSW adapter" ON)
option(BUILD_MNRU "Build MN-RU adapter" ON)
option(BUILD_WOLVERINE "Build Wolverine adapter" ON)
option(BUILD_TESTS "Build unit tests" ON)
option(BUILD_TOOLS "Build utility tools" ON)

# DiskANN variant selection (mutually exclusive to avoid namespace conflicts)
set(DISKANN_VARIANT "cleann" CACHE STRING "Choose DiskANN variant: original, cleann, both")
set_property(CACHE DISKANN_VARIANT PROPERTY STRINGS "original" "cleann" "both")

# Handle variant selection
if(DISKANN_VARIANT STREQUAL "original")
    set(BUILD_DISKANN ON)
    set(BUILD_CLEANN OFF)
    message(STATUS "Building with original DiskANN only")
elseif(DISKANN_VARIANT STREQUAL "cleann") 
    set(BUILD_DISKANN OFF)
    set(BUILD_CLEANN ON)
    message(STATUS "Building with CleANN only")
elseif(DISKANN_VARIANT STREQUAL "both")
    message(WARNING "Building both DiskANN variants may cause namespace conflicts")
    # Keep user settings
endif()

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/benchmark)

# Framework core library
add_subdirectory(src)
add_subdirectory(benchmark)

# Algorithm libraries
if(BUILD_WOLVERINE)
    add_subdirectory(algorithms/wolverine)
endif()

# MN-RU is header-only (uses hnswlib_method7), no separate library needed
# The adapter directly includes the headers

if(BUILD_DISKANN)
    add_subdirectory(algorithms/diskann)
endif()

# CleANN is built through the adapter CMakeLists.txt to avoid conflicts
# if(BUILD_CLEANN)
#     add_subdirectory(algorithms/CleANN)
# endif()

# Algorithm adapters
add_subdirectory(adapters)

# Build tests if enabled
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Build tools if enabled
if(BUILD_TOOLS)
    add_subdirectory(tools)
endif()

# Print configuration summary
message(STATUS "=== Configuration Summary ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "MKL found: ${HAVE_MKL}")
message(STATUS "Build DiskANN: ${BUILD_DISKANN}")
message(STATUS "Build FreshDISKANN: ${BUILD_FRESH_DISKANN}")
message(STATUS "Build CleANN: ${BUILD_CLEANN}")
message(STATUS "Build HNSW: ${BUILD_HNSW}")
message(STATUS "Build MN-RU: ${BUILD_MNRU}")
message(STATUS "Build Wolverine: ${BUILD_WOLVERINE}")
message(STATUS "Build tests: ${BUILD_TESTS}")
message(STATUS "Build tools: ${BUILD_TOOLS}")
message(STATUS "============================")

# Check algorithm availability
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/diskann)
    message(STATUS "DiskANN source found")
else()
    message(WARNING "DiskANN source not found in algorithms/diskann")
    set(BUILD_DISKANN OFF)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/MN-RU)
    message(STATUS "MN-RU source found")
else()
    message(WARNING "MN-RU source not found in algorithms/MN-RU")
    set(BUILD_MNRU OFF)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/wolverine)
    message(STATUS "Wolverine source found")
else()
    message(WARNING "Wolverine source not found in algorithms/wolverine")
    set(BUILD_WOLVERINE OFF)
endif()
