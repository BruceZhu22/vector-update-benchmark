# LM-DiskANN Adapter
# LM-DiskANN (Lazy Merge DiskANN) is a baseline algorithm from Greator paper

set(LMDISKANN_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/Greator/baseline/LM-DiskANN)
set(LMDISKANN_BUILD ${LMDISKANN_ROOT}/build)

# Check if LM-DiskANN library exists
if(NOT EXISTS ${LMDISKANN_BUILD}/src/libdiskann.a)
    message(WARNING "LM-DiskANN library not found. Please build LM-DiskANN first:")
    message(WARNING "  cd ${LMDISKANN_ROOT} && mkdir -p build && cd build && cmake .. && make -j")
    
    # Try to build it
    if(EXISTS ${LMDISKANN_ROOT}/CMakeLists.txt)
        message(STATUS "Attempting to build LM-DiskANN...")
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E make_directory ${LMDISKANN_BUILD}
            WORKING_DIRECTORY ${LMDISKANN_ROOT}
        )
        execute_process(
            COMMAND ${CMAKE_COMMAND} ..
            WORKING_DIRECTORY ${LMDISKANN_BUILD}
        )
        execute_process(
            COMMAND ${CMAKE_COMMAND} --build . --parallel
            WORKING_DIRECTORY ${LMDISKANN_BUILD}
        )
    endif()
endif()

# Include LM-DiskANN headers
include_directories(${LMDISKANN_ROOT}/include)

# Find MKL
find_path(MKL_INCLUDE_DIR mkl.h HINTS /usr/include/mkl /opt/intel/mkl/include)
if(MKL_INCLUDE_DIR)
    include_directories(${MKL_INCLUDE_DIR})
endif()

find_library(MKL_RT mkl_rt HINTS /usr/lib/x86_64-linux-gnu /opt/intel/mkl/lib/intel64)

# Create LM-DiskANN adapter library
add_library(lmdiskann_adapter STATIC
    lmdiskann_adapter.cpp
)

target_include_directories(lmdiskann_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${LMDISKANN_ROOT}/include
)

target_compile_definitions(lmdiskann_adapter PRIVATE
    USE_AVX2
)

# Link required libraries
find_package(OpenMP REQUIRED)

# MKL libraries
set(MKL_LIBS "")
if(MKL_RT)
    list(APPEND MKL_LIBS ${MKL_RT})
    message(STATUS "LM-DiskANN: Found MKL runtime library: ${MKL_RT}")
else()
    find_package(BLAS QUIET)
    find_package(LAPACK QUIET)
    if(BLAS_FOUND AND LAPACK_FOUND)
        list(APPEND MKL_LIBS ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
    else()
        message(WARNING "Neither MKL nor BLAS/LAPACK found - LM-DiskANN may have linking issues")
    endif()
endif()

# Link LM-DiskANN pre-built library if exists
if(EXISTS ${LMDISKANN_BUILD}/src/libdiskann.a)
    target_link_libraries(lmdiskann_adapter PUBLIC 
        ${LMDISKANN_BUILD}/src/libdiskann.a
        OpenMP::OpenMP_CXX
        aio
        ${MKL_LIBS}
    )
    message(STATUS "LM-DiskANN adapter configured successfully")
else()
    # Build from source if library not found
    file(GLOB LMDISKANN_SOURCES ${LMDISKANN_ROOT}/src/*.cpp)
    target_sources(lmdiskann_adapter PRIVATE ${LMDISKANN_SOURCES})
    target_link_libraries(lmdiskann_adapter PUBLIC 
        OpenMP::OpenMP_CXX
        aio
        ${MKL_LIBS}
    )
    message(STATUS "LM-DiskANN adapter configured (building from source)")
endif()

# Set compile options
target_compile_options(lmdiskann_adapter PRIVATE 
    -march=native
    -msse4.2
    -mavx2
    -mfma
    -fopenmp
    -O3
    -DNDEBUG
)

