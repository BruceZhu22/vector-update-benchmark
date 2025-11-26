# MN-RU Adapter

# Find MN-RU
set(MNRU_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/mnru)

# Include MN-RU headers
include_directories(${MNRU_ROOT}/include)

# Create MN-RU adapter library
add_library(mnru_adapter STATIC
    mnru_adapter.cpp
)

target_include_directories(mnru_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${MNRU_ROOT}/include
)

# Link required libraries
find_package(OpenMP REQUIRED)
target_link_libraries(mnru_adapter PUBLIC 
    OpenMP::OpenMP_CXX
    mnru_algorithm
)

# Set compile options
target_compile_options(mnru_adapter PRIVATE 
    -march=native
    -O3
    -DNDEBUG
    -fopenmp
)