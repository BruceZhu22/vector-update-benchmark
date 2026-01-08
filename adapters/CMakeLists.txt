# Algorithm Adapters
# 
# IMPORTANT: DiskANN-based algorithms (CleANN, Greator, IP-DiskANN, LM-DiskANN, FreshDiskANN)
# all use the 'diskann' namespace. Only ONE of these can be enabled at a time to avoid
# symbol conflicts during linking.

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

# CleANN adapter (DiskANN-based - mutually exclusive with other DiskANN variants)
if(BUILD_CLEANN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/CleANN)
    add_subdirectory(cleann)
endif()

# HNSW adapter using hnswlib
if(BUILD_HNSW AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/hnswlib)
    add_subdirectory(hnsw)
endif()

# Greator adapter (DiskANN-based with topology-aware updates)
# Note: Greator, IP-DiskANN, LM-DiskANN, and CleANN are mutually exclusive
if(BUILD_GREATOR AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/Greator)
    add_subdirectory(greator)
endif()

# IP-DiskANN adapter (In-Place update DiskANN - baseline from Greator)
if(BUILD_IPDISKANN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/Greator/baseline/IP-DiskANN)
    add_subdirectory(ipdiskann)
endif()

# LM-DiskANN adapter (Lazy Merge DiskANN - baseline from Greator)
if(BUILD_LMDISKANN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/Greator/baseline/LM-DiskANN)
    add_subdirectory(lmdiskann)
endif()

# You can add more algorithms here following the same pattern
# if(BUILD_NEW_ALGO AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../algorithms/new_algo)
#     add_subdirectory(new_algo)
# endif()
