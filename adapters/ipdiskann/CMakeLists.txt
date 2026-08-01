# IP-DiskANN Adapter
# IP-DiskANN is a baseline algorithm from Greator paper (In-Place update DiskANN)

set(IPDISKANN_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/Greator/baseline/IP-DiskANN)
set(IPDISKANN_BUILD ${IPDISKANN_ROOT}/build)

# Check if IP-DiskANN library exists
if(NOT EXISTS ${IPDISKANN_BUILD}/src/libdiskann.a)
    message(WARNING "IP-DiskANN library not found. Please build IP-DiskANN first:")
    message(WARNING "  cd ${IPDISKANN_ROOT} && mkdir -p build && cd build && cmake .. && make -j")
    
    # Try to build it
    if(EXISTS ${IPDISKANN_ROOT}/CMakeLists.txt)
        message(STATUS "Attempting to build IP-DiskANN...")
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E make_directory ${IPDISKANN_BUILD}
            WORKING_DIRECTORY ${IPDISKANN_ROOT}
        )
        execute_process(
            COMMAND ${CMAKE_COMMAND} ..
            WORKING_DIRECTORY ${IPDISKANN_BUILD}
        )
        execute_process(
            COMMAND ${CMAKE_COMMAND} --build . --parallel
            WORKING_DIRECTORY ${IPDISKANN_BUILD}
        )
    endif()
endif()

# Include IP-DiskANN headers
include_directories(${IPDISKANN_ROOT}/include)

# Find MKL
find_path(MKL_INCLUDE_DIR mkl.h HINTS /usr/include/mkl /opt/intel/mkl/include)
if(MKL_INCLUDE_DIR)
    include_directories(${MKL_INCLUDE_DIR})
endif()

find_library(MKL_RT mkl_rt HINTS /usr/lib/x86_64-linux-gnu /opt/intel/mkl/lib/intel64)

# Create IP-DiskANN adapter library
add_library(ipdiskann_adapter STATIC
    ipdiskann_adapter.cpp
)

target_include_directories(ipdiskann_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${IPDISKANN_ROOT}/include
)

target_compile_definitions(ipdiskann_adapter PRIVATE
    USE_AVX2
)

# Link required libraries
find_package(OpenMP REQUIRED)

# MKL libraries
set(MKL_LIBS "")
if(MKL_RT)
    list(APPEND MKL_LIBS ${MKL_RT})
    message(STATUS "IP-DiskANN: Found MKL runtime library: ${MKL_RT}")
else()
    find_package(BLAS QUIET)
    find_package(LAPACK QUIET)
    if(BLAS_FOUND AND LAPACK_FOUND)
        list(APPEND MKL_LIBS ${BLAS_LIBRARIES} ${LAPACK_LIBRARIES})
    else()
        message(WARNING "Neither MKL nor BLAS/LAPACK found - IP-DiskANN may have linking issues")
    endif()
endif()

# Link IP-DiskANN pre-built library if exists
if(EXISTS ${IPDISKANN_BUILD}/src/libdiskann.a)
    target_link_libraries(ipdiskann_adapter PUBLIC 
        ${IPDISKANN_BUILD}/src/libdiskann.a
        OpenMP::OpenMP_CXX
        aio
        ${MKL_LIBS}
    )
    message(STATUS "IP-DiskANN adapter configured successfully")
else()
    # Build from source if library not found
    file(GLOB IPDISKANN_SOURCES ${IPDISKANN_ROOT}/src/*.cpp)
    target_sources(ipdiskann_adapter PRIVATE ${IPDISKANN_SOURCES})
    target_link_libraries(ipdiskann_adapter PUBLIC 
        OpenMP::OpenMP_CXX
        aio
        ${MKL_LIBS}
    )
    message(STATUS "IP-DiskANN adapter configured (building from source)")
endif()

# Set compile options
target_compile_options(ipdiskann_adapter PRIVATE 
    -march=native
    -msse4.2
    -mavx2
    -mfma
    -fopenmp
    -O3
    -DNDEBUG
)

