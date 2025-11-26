# Algorithm Adapters

# DiskANN adapter (includes Fresh-DiskANN functionality)
if(BUILD_DISKANN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/diskann)
    add_subdirectory(diskann)
endif()

# MN-RU adapter (uses header-only hnswlib_method7 from MN-RU)
if(BUILD_MNRU AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/MN-RU)
    add_subdirectory(mnru)
endif()

# Wolverine adapter  
if(BUILD_WOLVERINE AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/wolverine)
    add_subdirectory(wolverine)
endif()

# CleANN adapter
if(BUILD_CLEANN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/CleANN)
    add_subdirectory(cleann)
endif()

# HNSW adapter using hnswlib
if(BUILD_HNSW AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/hnswlib)
    add_subdirectory(hnsw)
endif()

# You can add more algorithms here following the same pattern
# if(BUILD_NEW_ALGO AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/new_algo)
#     add_subdirectory(new_algo)
# endif()
