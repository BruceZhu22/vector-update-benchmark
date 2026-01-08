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
option(BUILD_CLEANN "Build CleANN adapter" OFF)
option(BUILD_HNSW "Build HNSW adapter" ON)
option(BUILD_MNRU "Build MN-RU adapter" ON)
option(BUILD_WOLVERINE "Build Wolverine adapter" ON)
option(BUILD_GREATOR "Build Greator adapter (topology-aware DiskANN updates)" OFF)
option(BUILD_IPDISKANN "Build IP-DiskANN adapter (In-Place update DiskANN)" OFF)
option(BUILD_LMDISKANN "Build LM-DiskANN adapter (Lazy Merge DiskANN)" OFF)
option(BUILD_TESTS "Build unit tests" ON)
option(BUILD_TOOLS "Build utility tools" ON)

# DiskANN variant selection (mutually exclusive to avoid namespace conflicts)
# Available options: original, cleann, greator, ipdiskann, lmdiskann, none
set(DISKANN_VARIANT "greator" CACHE STRING "Choose DiskANN variant: original, cleann, greator, ipdiskann, lmdiskann, none")
set_property(CACHE DISKANN_VARIANT PROPERTY STRINGS "original" "cleann" "greator" "ipdiskann" "lmdiskann" "none")

# Handle variant selection - Only ONE DiskANN-based algorithm can be enabled
# All these algorithms use 'diskann' namespace and would cause symbol conflicts
message(STATUS "Selected DiskANN variant: ${DISKANN_VARIANT}")

# First, disable all DiskANN variants
set(BUILD_DISKANN OFF)
set(BUILD_CLEANN OFF)
set(BUILD_GREATOR OFF)
set(BUILD_IPDISKANN OFF)
set(BUILD_LMDISKANN OFF)

# Then enable only the selected variant
if(DISKANN_VARIANT STREQUAL "original")
    set(BUILD_DISKANN ON)
    message(STATUS "Building with original DiskANN")
elseif(DISKANN_VARIANT STREQUAL "cleann") 
    set(BUILD_CLEANN ON)
    message(STATUS "Building with CleANN (DiskANN with bridge cleaning)")
elseif(DISKANN_VARIANT STREQUAL "greator")
    set(BUILD_GREATOR ON)
    message(STATUS "Building with Greator (DiskANN with topology-aware updates)")
elseif(DISKANN_VARIANT STREQUAL "ipdiskann")
    set(BUILD_IPDISKANN ON)
    message(STATUS "Building with IP-DiskANN (In-Place update DiskANN)")
elseif(DISKANN_VARIANT STREQUAL "lmdiskann")
    set(BUILD_LMDISKANN ON)
    message(STATUS "Building with LM-DiskANN (Lazy Merge DiskANN)")
elseif(DISKANN_VARIANT STREQUAL "none")
    message(STATUS "No DiskANN variant selected")
else()
    message(WARNING "Unknown DISKANN_VARIANT: ${DISKANN_VARIANT}, defaulting to greator")
    set(BUILD_GREATOR ON)
endif()

# Add compile definitions for conditional compilation in source files
if(BUILD_CLEANN)
    add_compile_definitions(BUILD_CLEANN)
endif()
if(BUILD_GREATOR)
    add_compile_definitions(BUILD_GREATOR)
endif()
if(BUILD_IPDISKANN)
    add_compile_definitions(BUILD_IPDISKANN)
endif()
if(BUILD_LMDISKANN)
    add_compile_definitions(BUILD_LMDISKANN)
endif()
if(BUILD_DISKANN)
    add_compile_definitions(BUILD_DISKANN)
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

# CleANN, Greator, IP-DiskANN, LM-DiskANN are built through adapter CMakeLists.txt
# They include their own sources to avoid conflicts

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
message(STATUS "DiskANN variant: ${DISKANN_VARIANT}")
message(STATUS "  Build DiskANN: ${BUILD_DISKANN}")
message(STATUS "  Build CleANN: ${BUILD_CLEANN}")
message(STATUS "  Build Greator: ${BUILD_GREATOR}")
message(STATUS "  Build IP-DiskANN: ${BUILD_IPDISKANN}")
message(STATUS "  Build LM-DiskANN: ${BUILD_LMDISKANN}")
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
    if(BUILD_DISKANN)
    message(WARNING "DiskANN source not found in algorithms/diskann")
    set(BUILD_DISKANN OFF)
    endif()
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

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/Greator)
    message(STATUS "Greator source found")
else()
    if(BUILD_GREATOR)
        message(WARNING "Greator source not found in algorithms/Greator")
        set(BUILD_GREATOR OFF)
    endif()
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/Greator/baseline/IP-DiskANN)
    message(STATUS "IP-DiskANN source found")
else()
    if(BUILD_IPDISKANN)
        message(WARNING "IP-DiskANN source not found")
        set(BUILD_IPDISKANN OFF)
    endif()
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/Greator/baseline/LM-DiskANN)
    message(STATUS "LM-DiskANN source found")
else()
    if(BUILD_LMDISKANN)
        message(WARNING "LM-DiskANN source not found")
        set(BUILD_LMDISKANN OFF)
    endif()
endif()
