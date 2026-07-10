# DiskANN Adapter
# Use -DDISKANN_VARIANT=original to enable this adapter

set(DISKANN_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/diskann)
set(DISKANN_BUILD ${DISKANN_ROOT}/build)

add_library(diskann_adapter STATIC diskann_adapter.cpp)

target_include_directories(diskann_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${DISKANN_ROOT}/include
)

target_compile_definitions(diskann_adapter PRIVATE
    USE_AVX2
    BUILD_DISKANN
)

find_package(OpenMP REQUIRED)

# Link libdiskann.a if it exists
if(EXISTS ${DISKANN_BUILD}/src/libdiskann.a)
    # Find MKL
    if(DEFINED ENV{MKLROOT})
        set(MKL_ROOT $ENV{MKLROOT})
    else()
        set(MKL_ROOT "/usr/include/mkl")
    endif()
    
    target_link_libraries(diskann_adapter PUBLIC 
        ${DISKANN_BUILD}/src/libdiskann.a
        OpenMP::OpenMP_CXX
        aio
        mkl_intel_lp64
        mkl_gnu_thread
        mkl_core
        gomp
        pthread
        m
        dl
    )
    message(STATUS "DiskANN adapter: Found library at ${DISKANN_BUILD}/src/libdiskann.a")
else()
    target_link_libraries(diskann_adapter PUBLIC 
        OpenMP::OpenMP_CXX
    )
    message(WARNING "DiskANN adapter: libdiskann.a not found")
endif()

target_compile_options(diskann_adapter PRIVATE 
    -march=native
    -msse4.2
    -mavx2
    -mfma
    -fopenmp
    -O3
    -DNDEBUG
)