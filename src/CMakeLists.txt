# Framework Core Library
add_library(framework_core
    vector_index_adapter.cpp
    benchmark_framework.cpp  
    config_manager.cpp
    dataset.cpp
    dataset_manager.cpp
    utils.cpp
)

target_include_directories(framework_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
)

target_link_libraries(framework_core
    Threads::Threads
)

# Try to find and link yaml-cpp
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(YAML_CPP yaml-cpp)
    if(YAML_CPP_FOUND)
        target_link_libraries(framework_core ${YAML_CPP_LIBRARIES})
        target_include_directories(framework_core PRIVATE ${YAML_CPP_INCLUDE_DIRS})
        target_compile_definitions(framework_core PRIVATE HAVE_YAML_CPP)
        message(STATUS "Found yaml-cpp, configuration support enabled")
    else()
        message(WARNING "yaml-cpp not found, using simple config parsing")
    endif()
else()
    message(WARNING "PkgConfig not found, using simple config parsing")
endif()
