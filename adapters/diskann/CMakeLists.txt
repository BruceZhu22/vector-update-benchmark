# DiskANN Adapter (original Microsoft DiskANN)
# Link against prebuilt libdiskann_s.a (same pattern as Greator adapter).

set(DISKANN_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/diskann)
set(DISKANN_BUILD ${DISKANN_ROOT}/build)

if(NOT EXISTS ${DISKANN_BUILD}/src/libdiskann_s.a)
    message(WARNING "Original DiskANN library not found at ${DISKANN_BUILD}/src/libdiskann_s.a")
    message(WARNING "  cd ${DISKANN_ROOT} && mkdir -p build && cd build && cmake .. && make -j")
    return()
endif()

find_path(MKL_INCLUDE_DIR mkl.h HINTS /usr/include/mkl /opt/intel/mkl/include)
if(MKL_INCLUDE_DIR)
    include_directories(${MKL_INCLUDE_DIR})
endif()
find_library(MKL_RT mkl_rt HINTS /usr/lib/x86_64-linux-gnu /opt/intel/mkl/lib/intel64)

find_package(OpenMP REQUIRED)
find_package(TBB QUIET)

add_library(diskann_adapter STATIC diskann_adapter.cpp)

target_include_directories(diskann_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${DISKANN_ROOT}/include
    ${MKL_INCLUDE_DIR}
)

target_compile_definitions(diskann_adapter PRIVATE USE_AVX2)

set(MKL_LIBS "")
if(MKL_RT)
    list(APPEND MKL_LIBS ${MKL_RT})
endif()

set(DISKANN_EXTRA_LIBS aio)
if(TBB_FOUND)
    list(APPEND DISKANN_EXTRA_LIBS TBB::tbb)
endif()

target_link_libraries(diskann_adapter PUBLIC
    ${DISKANN_BUILD}/src/libdiskann_s.a
    OpenMP::OpenMP_CXX
    ${DISKANN_EXTRA_LIBS}
    ${MKL_LIBS}
)

target_compile_options(diskann_adapter PRIVATE
    -march=native
    -msse4.2
    -mavx2
    -mfma
    -fopenmp
    -O3
    -DNDEBUG
)
