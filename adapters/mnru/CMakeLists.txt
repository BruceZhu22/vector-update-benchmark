# MN-RU Adapter
# Uses the MN-RU (Multi-Node Routing Update) algorithm based on hnswlib_method7

set(MNRU_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../algorithms/MN-RU)

# Create MN-RU adapter library
add_library(mnru_adapter STATIC
    mnru_adapter.cpp
)

target_include_directories(mnru_adapter PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
)
# method7 must stay PRIVATE so it does not collide with vanilla/Wolverine hnswlib
# on dependent targets (ODR / wrong HierarchicalNSW layout).
target_include_directories(mnru_adapter PRIVATE
    ${MNRU_ROOT}/external/hnswlib_method7
)

# Link required libraries
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(mnru_adapter PUBLIC OpenMP::OpenMP_CXX)
endif()

# Set compile options
target_compile_options(mnru_adapter PRIVATE 
    -march=native
    -O3
    -DNDEBUG
)

# Note: hnswlib is header-only, so no need to link a library
