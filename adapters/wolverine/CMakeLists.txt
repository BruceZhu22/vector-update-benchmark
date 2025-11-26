# Wolverine Adapter

# Find Wolverine
set(WOLVERINE_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/wolverine)

# Include Wolverine headers
include_directories(${WOLVERINE_ROOT}/include)

# Create Wolverine adapter library
add_library(wolverine_adapter STATIC
    wolverine_adapter.cpp
)

target_include_directories(wolverine_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${WOLVERINE_ROOT}/include
)

target_compile_definitions(wolverine_adapter PRIVATE
    USE_AVX2
)

# Link required libraries
find_package(OpenMP REQUIRED)
target_link_libraries(wolverine_adapter PUBLIC 
    OpenMP::OpenMP_CXX
    wolverine_algorithm
)

# Set compile options
target_compile_options(wolverine_adapter PRIVATE 
    -march=native
    -msse4.2
    -mavx2
    -mfma
    -fopenmp
    -O3
    -DNDEBUG
)