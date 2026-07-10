// ===================================================================
// diskann_native_test.cpp
// Test DiskANN variants using NATIVE API (bypassing adapter framework)
// to isolate adapter overhead from algorithm performance.
//
// Build with -DDISKANN_VARIANT=original for original DiskANN
// Build with -DDISKANN_VARIANT=greator for Greator (or ipdiskann/lmdiskann)
// ===================================================================
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <numeric>
#include <unordered_set>
#include <random>
#include <omp.h>
#include <sys/resource.h>

// Original DiskANN headers
#ifdef BUILD_DISKANN
#include "index.h"
#include "parameters.h"
#include "utils.h"
#include "index_factory.h"
#endif

// Greator / IP-DiskANN / LM-DiskANN share the same API
#if defined(BUILD_GREATOR) || defined(BUILD_IPDISKANN) || defined(BUILD_LMDISKANN)
#include "index.h"
#include "parameters.h"
#include "utils.h"
#endif

// -------------------------------------------------------------------
// fvecs / ivecs loaders
// -------------------------------------------------------------------
static std::vector<std::vector<float>> load_fvecs(const std::string& path, size_t max_n = 0) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    std::vector<std::vector<float>> data;
    while (in.peek() != EOF) {
        int dim;
        in.read(reinterpret_cast<char*>(&dim), 4);
        if (!in) break;
        std::vector<float> v(dim);
        in.read(reinterpret_cast<char*>(v.data()), dim * sizeof(float));
        data.push_back(std::move(v));
        if (max_n > 0 && data.size() >= max_n) break;
    }
    return data;
}

static std::vector<std::vector<int>> load_ivecs(const std::string& path, size_t max_n = 0) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path);
    std::vector<std::vector<int>> data;
    while (in.peek() != EOF) {
        int dim;
        in.read(reinterpret_cast<char*>(&dim), 4);
        if (!in) break;
        std::vector<int> v(dim);
        in.read(reinterpret_cast<char*>(v.data()), dim * sizeof(int));
        data.push_back(std::move(v));
        if (max_n > 0 && data.size() >= max_n) break;
    }
    return data;
}

static size_t get_memory_kb() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss;
}

// Compute recall@K given result IDs and ground truth
static double compute_recall(const std::vector<uint32_t>& result_ids,
                              const std::vector<int>& gt, size_t K) {
    std::unordered_set<int> gt_set(gt.begin(), gt.begin() + std::min(K, gt.size()));
    size_t hits = 0;
    for (size_t i = 0; i < std::min(K, result_ids.size()); i++) {
        if (gt_set.count(static_cast<int>(result_ids[i]))) hits++;
    }
    return static_cast<double>(hits) / K;
}

// ===================================================================
// ORIGINAL DISKANN TEST (3-template-param, AbstractDataStore/GraphStore)
// ===================================================================
#ifdef BUILD_DISKANN

void test_original_diskann(
    const std::vector<std::vector<float>>& base_data,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<int>>& groundtruth,
    size_t build_n, size_t insert_n, int num_threads)
{
    const size_t dim = base_data[0].size();
    const size_t K = 10;
    const size_t total_n = build_n + insert_n;
    
    std::cout << "\n======================================================\n";
    std::cout << " Original DiskANN Native Test\n";
    std::cout << " Build=" << build_n << ", Insert=" << insert_n
              << ", dim=" << dim << ", threads=" << num_threads << "\n";
    std::cout << "======================================================\n\n";

    // ---------------------------------------------------------------
    // Test 1: Static Index (no dynamic_index)
    //   - search() path (ScratchStoreManager + shared_lock + per-node locks)
    //   - optimize_index_layout() + search_with_optimized_layout() (lock-free FastL2)
    // ---------------------------------------------------------------
    {
        std::cout << "--- Test 1: Static Index ---\n";
        
        auto write_params = std::make_shared<diskann::IndexWriteParameters>(
            diskann::IndexWriteParametersBuilder(200, 64) // L=200, R=64
                .with_alpha(1.2f)
                .with_num_threads(num_threads)
                .build()
        );
        // Set initial search L to 300 so scratch spaces are pre-allocated large enough
        auto search_params = std::make_shared<diskann::IndexSearchParams>(300, num_threads);
        
        diskann::Index<float, uint32_t, uint32_t> index(
            diskann::Metric::L2, dim, build_n + 1,
            write_params, search_params,
            1,      // num_frozen_pts
            false,  // dynamic_index = false for static
            false,  // enable_tags = false
            false,  // concurrent_consolidate
            false,  // pq_dist_build
            0,      // num_pq_chunks
            false,  // use_opq
            false   // filtered_index
        );
        
        // Prepare aligned data [build_n × aligned_dim]
        size_t aligned_dim = ((dim + 7) / 8) * 8;
        float* aligned_data;
        size_t alloc_size = build_n * aligned_dim * sizeof(float);
        diskann::alloc_aligned((void**)&aligned_data, alloc_size, 8 * sizeof(float));
        memset(aligned_data, 0, alloc_size);
        
        for (size_t i = 0; i < build_n; i++) {
            memcpy(aligned_data + i * aligned_dim, base_data[i].data(), dim * sizeof(float));
        }
        
        // Build
        std::vector<uint32_t> tags(build_n);
        std::iota(tags.begin(), tags.end(), 0);
        
        auto t0 = std::chrono::high_resolution_clock::now();
        index.build(aligned_data, build_n, tags);
        auto t1 = std::chrono::high_resolution_clock::now();
        double build_sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "Static build: " << build_sec << "s (" 
                  << build_n / build_sec << " pts/s)\n";
        
        // Search with search()
        std::cout << "\n[Static search() path - ScratchStoreManager + locks]\n";
        std::cout << "L\tRecall@10\tQPS\n";
        
        std::vector<uint32_t> L_values = {10, 20, 50, 100, 150, 200, 300};
        for (uint32_t L : L_values) {
            if (L < K) continue;
            
            std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
            
            auto qs = std::chrono::high_resolution_clock::now();
            omp_set_num_threads(num_threads);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
                index.search(queries[i].data(), K, L,
                            all_results[i].data(), nullptr);
            }
            auto qe = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(qe - qs).count();
            double qps = queries.size() / elapsed;
            
            double avg_recall = 0;
            for (size_t i = 0; i < queries.size(); i++) {
                avg_recall += compute_recall(all_results[i], groundtruth[i], K);
            }
            avg_recall /= queries.size();
            
            printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
        }
        
        // Now test search_with_optimized_layout (FastL2, lock-free)
        // NOTE: optimize_index_layout uses DistanceFastL2 which can segfault
        // on some builds. Skip for now since static search() already works.
        // The FastL2 path is the optimal static DiskANN search path but
        // requires careful setup of the distance function.
        /*
        std::cout << "\n[Static search_with_optimized_layout() - lock-free FastL2]\n";
        std::cout << "L\tRecall@10\tQPS\n";
        
        index.optimize_index_layout();
        
        for (uint32_t L : L_values) {
            if (L < K) continue;
            
            std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
            
            auto qs = std::chrono::high_resolution_clock::now();
            omp_set_num_threads(num_threads);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
                index.search_with_optimized_layout(queries[i].data(), K, L,
                                                    all_results[i].data());
            }
            auto qe = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(qe - qs).count();
            double qps = queries.size() / elapsed;
            
            double avg_recall = 0;
            for (size_t i = 0; i < queries.size(); i++) {
                avg_recall += compute_recall(all_results[i], groundtruth[i], K);
            }
            avg_recall /= queries.size();
            
            printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
        }
        */
        
        diskann::aligned_free(aligned_data);
    }
    
    // ---------------------------------------------------------------
    // Test 2: Dynamic Index (dynamic_index=true, enable_tags=true)
    //   - Build with tags → search_with_tags() → insert 20K → search again
    // ---------------------------------------------------------------
    {
        std::cout << "\n--- Test 2: Dynamic Index ---\n";
        
        auto write_params = std::make_shared<diskann::IndexWriteParameters>(
            diskann::IndexWriteParametersBuilder(200, 64) // L=200, R=64
                .with_alpha(1.2f)
                .with_num_threads(num_threads)
                .build()
        );
        // Set initial search L to 300 so scratch spaces are pre-allocated large enough
        auto search_params = std::make_shared<diskann::IndexSearchParams>(300, num_threads);
        
        diskann::Index<float, uint32_t, uint32_t> index(
            diskann::Metric::L2, dim, total_n + 10,
            write_params, search_params,
            1,      // num_frozen_pts
            true,   // dynamic_index = true
            true,   // enable_tags = true
            false, false, 0, false, false
        );
        
        // Prepare aligned data [build_n × aligned_dim]
        size_t aligned_dim = ((dim + 7) / 8) * 8;
        float* aligned_data;
        size_t alloc_size = build_n * aligned_dim * sizeof(float);
        diskann::alloc_aligned((void**)&aligned_data, alloc_size, 8 * sizeof(float));
        memset(aligned_data, 0, alloc_size);
        
        for (size_t i = 0; i < build_n; i++) {
            memcpy(aligned_data + i * aligned_dim, base_data[i].data(), dim * sizeof(float));
        }
        
        // Build with tags
        std::vector<uint32_t> tags(build_n);
        std::iota(tags.begin(), tags.end(), 0);
        
        auto t0 = std::chrono::high_resolution_clock::now();
        index.build(aligned_data, build_n, tags);
        auto t1 = std::chrono::high_resolution_clock::now();
        double build_sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "Dynamic build: " << build_sec << "s (" 
                  << build_n / build_sec << " pts/s)\n";
        
        // Search with search_with_tags (pre-insert)
        std::cout << "\n[Dynamic search_with_tags() - pre-insert]\n";
        std::cout << "L\tRecall@10\tQPS\n";
        
        std::vector<uint32_t> L_values = {10, 20, 50, 100, 150, 200, 300};
        for (uint32_t L : L_values) {
            if (L < K) continue;
            
            std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
            
            auto qs = std::chrono::high_resolution_clock::now();
            omp_set_num_threads(num_threads);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
                uint32_t tags_out[10];
                float dists_out[10];
                std::vector<float*> res_vecs;
                index.search_with_tags(queries[i].data(), K, L,
                                       tags_out, dists_out, res_vecs);
                for (size_t j = 0; j < K; j++) {
                    all_results[i][j] = tags_out[j];
                }
            }
            auto qe = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(qe - qs).count();
            double qps = queries.size() / elapsed;
            
            double avg_recall = 0;
            for (size_t i = 0; i < queries.size(); i++) {
                avg_recall += compute_recall(all_results[i], groundtruth[i], K);
            }
            avg_recall /= queries.size();
            
            printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
        }
        
        // Also test search() on dynamic index (returns location IDs, not tags)
        // Location IDs = tags when built with sequential tags 0..N-1
        std::cout << "\n[Dynamic search() path - returns location IDs]\n";
        std::cout << "L\tRecall@10\tQPS\n";
        
        for (uint32_t L : L_values) {
            if (L < K) continue;
            
            std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
            
            auto qs = std::chrono::high_resolution_clock::now();
            omp_set_num_threads(num_threads);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
                index.search(queries[i].data(), K, L,
                            all_results[i].data(), nullptr);
            }
            auto qe = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(qe - qs).count();
            double qps = queries.size() / elapsed;
            
            double avg_recall = 0;
            for (size_t i = 0; i < queries.size(); i++) {
                avg_recall += compute_recall(all_results[i], groundtruth[i], K);
            }
            avg_recall /= queries.size();
            
            printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
        }
        
        // Insert phase
        std::cout << "\n[Inserting " << insert_n << " points...]\n";
        
        auto ins_start = std::chrono::high_resolution_clock::now();
        #pragma omp parallel for num_threads(num_threads) schedule(dynamic)
        for (int64_t i = 0; i < (int64_t)insert_n; i++) {
            size_t idx = build_n + i;
            // Need aligned data for insert_point
            float aligned_vec[256] __attribute__((aligned(32)));  // SIFT dim=128, aligned_dim=128
            memset(aligned_vec, 0, sizeof(aligned_vec));
            memcpy(aligned_vec, base_data[idx].data(), dim * sizeof(float));
            index.insert_point(aligned_vec, static_cast<uint32_t>(idx));
        }
        auto ins_end = std::chrono::high_resolution_clock::now();
        double ins_sec = std::chrono::duration<double>(ins_end - ins_start).count();
        std::cout << "Insert: " << ins_sec << "s (" 
                  << insert_n / ins_sec << " pts/s)\n";
        
        // Search after insert (with tags)
        std::cout << "\n[Dynamic search_with_tags() - post-insert]\n";
        std::cout << "L\tRecall@10\tQPS\n";
        
        for (uint32_t L : L_values) {
            if (L < K) continue;
            
            std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
            
            auto qs = std::chrono::high_resolution_clock::now();
            omp_set_num_threads(num_threads);
            #pragma omp parallel for schedule(dynamic, 1)
            for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
                uint32_t tags_out[10];
                float dists_out[10];
                std::vector<float*> res_vecs;
                index.search_with_tags(queries[i].data(), K, L,
                                       tags_out, dists_out, res_vecs);
                for (size_t j = 0; j < K; j++) {
                    all_results[i][j] = tags_out[j];
                }
            }
            auto qe = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(qe - qs).count();
            double qps = queries.size() / elapsed;
            
            double avg_recall = 0;
            for (size_t i = 0; i < queries.size(); i++) {
                avg_recall += compute_recall(all_results[i], groundtruth[i], K);
            }
            avg_recall /= queries.size();
            
            printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
        }
        
        diskann::aligned_free(aligned_data);
    }
}

#endif // BUILD_DISKANN

// ===================================================================
// GREATOR / IP-DISKANN / LM-DISKANN TEST (2-template-param)
// ===================================================================
#if defined(BUILD_GREATOR) || defined(BUILD_IPDISKANN) || defined(BUILD_LMDISKANN)

#if defined(BUILD_GREATOR)
static const char* VARIANT_NAME = "Greator";
#elif defined(BUILD_IPDISKANN)
static const char* VARIANT_NAME = "IP-DiskANN";
#else
static const char* VARIANT_NAME = "LM-DiskANN";
#endif

void test_variant_diskann(
    const std::vector<std::vector<float>>& base_data,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::vector<int>>& groundtruth,
    size_t build_n, size_t insert_n, int num_threads)
{
    const size_t dim = base_data[0].size();
    const size_t K = 10;
    const size_t total_n = build_n + insert_n;
    
    std::cout << "\n======================================================\n";
    std::cout << " " << VARIANT_NAME << " Native Test\n";
    std::cout << " Build=" << build_n << ", Insert=" << insert_n
              << ", dim=" << dim << ", threads=" << num_threads << "\n";
    std::cout << "======================================================\n\n";

    // Create index
    diskann::Index<float, uint32_t> index(
        diskann::Metric::L2,
        dim,
        total_n + 10,  // max_points
        true,          // dynamic_index
        false,         // save_index_in_one_file
        true,          // enable_tags
        false          // support_eager_delete
    );
    
    // Build parameters
    diskann::Parameters params;
    params.Set<unsigned>("R", 64u);        // max_degree
    params.Set<unsigned>("L", 200u);       // build L
    params.Set<unsigned>("C", 64u);        // max_occlusion_size = R
    params.Set<float>("alpha", 1.2f);
    params.Set<unsigned>("num_threads", static_cast<unsigned>(num_threads));
    params.Set<bool>("saturate_graph", false);
    params.Set<unsigned>("num_rnds", 2u);
    
    // Prepare flat data
    std::vector<float> flat_data(build_n * dim);
    for (size_t i = 0; i < build_n; i++) {
        memcpy(flat_data.data() + i * dim, base_data[i].data(), dim * sizeof(float));
    }
    
    std::vector<uint32_t> tags(build_n);
    std::iota(tags.begin(), tags.end(), 0);
    
    // Build
    auto t0 = std::chrono::high_resolution_clock::now();
    index.build_from_data(flat_data.data(), build_n, dim, params, tags);
    auto t1 = std::chrono::high_resolution_clock::now();
    double build_sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Build: " << build_sec << "s (" 
              << build_n / build_sec << " pts/s)\n";
    
    // Enable delete for dynamic operations
    index.enable_delete();
    
    std::vector<uint32_t> L_values = {10, 20, 50, 100, 150, 200, 300};
    
    // ---------------------------------------------------------------
    // Test 1: search() - returns location IDs (with per-node locks for dynamic)
    // ---------------------------------------------------------------
    std::cout << "\n--- search() path (per-node locks, robin_set alloc/call) ---\n";
    std::cout << "L\tRecall@10\tQPS\n";
    
    for (uint32_t L : L_values) {
        if (L < K) continue;
        
        std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
        
        auto qs = std::chrono::high_resolution_clock::now();
        omp_set_num_threads(num_threads);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
            unsigned indices[10];
            float distances[10];
            index.search(queries[i].data(), K, L, indices, distances);
            for (size_t j = 0; j < K; j++) {
                all_results[i][j] = indices[j];
            }
        }
        auto qe = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(qe - qs).count();
        double qps = queries.size() / elapsed;
        
        // Note: search() returns location IDs.
        // Since we used sequential tags 0..N-1, location_id == tag for initial build
        double avg_recall = 0;
        for (size_t i = 0; i < queries.size(); i++) {
            avg_recall += compute_recall(all_results[i], groundtruth[i], K);
        }
        avg_recall /= queries.size();
        
        printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
    }
    
    // ---------------------------------------------------------------
    // Test 2: search_with_tags() - standard tag-based search
    // ---------------------------------------------------------------
    std::cout << "\n--- search_with_tags() path (standard) ---\n";
    std::cout << "L\tRecall@10\tQPS\n";
    
    for (uint32_t L : L_values) {
        if (L < K) continue;
        
        std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
        
        auto qs = std::chrono::high_resolution_clock::now();
        omp_set_num_threads(num_threads);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
            uint32_t tags_out[10];
            float dists_out[10];
            index.search_with_tags(queries[i].data(), K, L, tags_out, dists_out);
        }
        auto qe = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(qe - qs).count();
        double qps = queries.size() / elapsed;
        
        // For recall, re-run storing results
        double avg_recall = 0;
        for (size_t i = 0; i < queries.size(); i++) {
            uint32_t tags_out[10];
            float dists_out[10];
            index.search_with_tags(queries[i].data(), K, L, tags_out, dists_out);
            std::vector<uint32_t> res(tags_out, tags_out + K);
            avg_recall += compute_recall(res, groundtruth[i], K);
        }
        avg_recall /= queries.size();
        
        printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
    }
    
    // ---------------------------------------------------------------
    // Test 3: search_with_tags_fast() - lock-free fast path
    // ---------------------------------------------------------------
    std::cout << "\n--- search_with_tags_fast() path (thread-local visited, no per-node locks) ---\n";
    std::cout << "L\tRecall@10\tQPS\n";
    
    for (uint32_t L : L_values) {
        if (L < K) continue;
        
        std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
        
        auto qs = std::chrono::high_resolution_clock::now();
        omp_set_num_threads(num_threads);
        #pragma omp parallel
        {
            // Thread-local scratch buffers
            unsigned scratch_indices[512];
            float scratch_distances[512];
            
            #pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
                uint32_t tags_out[10];
                float dists_out[10];
                index.search_with_tags_fast(queries[i].data(), K, L,
                                            tags_out, dists_out,
                                            scratch_indices, scratch_distances);
                for (size_t j = 0; j < K; j++) {
                    all_results[i][j] = tags_out[j];
                }
            }
        }
        auto qe = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(qe - qs).count();
        double qps = queries.size() / elapsed;
        
        double avg_recall = 0;
        for (size_t i = 0; i < queries.size(); i++) {
            avg_recall += compute_recall(all_results[i], groundtruth[i], K);
        }
        avg_recall /= queries.size();
        
        printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
    }
    
    // ---------------------------------------------------------------
    // Insert phase
    // ---------------------------------------------------------------
    std::cout << "\n--- Inserting " << insert_n << " points ---\n";
    
    auto ins_start = std::chrono::high_resolution_clock::now();
    size_t success_count = 0;
    #pragma omp parallel for num_threads(num_threads) schedule(dynamic) reduction(+:success_count)
    for (int64_t i = 0; i < (int64_t)insert_n; i++) {
        size_t idx = build_n + i;
        int ret = index.insert_point(base_data[idx].data(), params,
                                     static_cast<uint32_t>(idx));
        if (ret == 0) success_count++;
    }
    auto ins_end = std::chrono::high_resolution_clock::now();
    double ins_sec = std::chrono::duration<double>(ins_end - ins_start).count();
    std::cout << "Inserted " << success_count << "/" << insert_n
              << " in " << ins_sec << "s (" 
              << insert_n / ins_sec << " pts/s)\n";
    
    // ---------------------------------------------------------------
    // Post-insert search: search_with_tags_fast()
    // ---------------------------------------------------------------
    std::cout << "\n--- search_with_tags_fast() after insert ---\n";
    std::cout << "L\tRecall@10\tQPS\n";
    
    for (uint32_t L : L_values) {
        if (L < K) continue;
        
        std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
        
        auto qs = std::chrono::high_resolution_clock::now();
        omp_set_num_threads(num_threads);
        #pragma omp parallel
        {
            unsigned scratch_indices[512];
            float scratch_distances[512];
            
            #pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
                uint32_t tags_out[10];
                float dists_out[10];
                index.search_with_tags_fast(queries[i].data(), K, L,
                                            tags_out, dists_out,
                                            scratch_indices, scratch_distances);
                for (size_t j = 0; j < K; j++) {
                    all_results[i][j] = tags_out[j];
                }
            }
        }
        auto qe = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(qe - qs).count();
        double qps = queries.size() / elapsed;
        
        double avg_recall = 0;
        for (size_t i = 0; i < queries.size(); i++) {
            avg_recall += compute_recall(all_results[i], groundtruth[i], K);
        }
        avg_recall /= queries.size();
        
        printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
    }
    
    // ---------------------------------------------------------------
    // Post-insert: search_with_tags() (standard, for comparison)
    // ---------------------------------------------------------------
    std::cout << "\n--- search_with_tags() after insert ---\n";
    std::cout << "L\tRecall@10\tQPS\n";
    
    for (uint32_t L : L_values) {
        if (L < K) continue;
        
        std::vector<std::vector<uint32_t>> all_results(queries.size(), std::vector<uint32_t>(K));
        
        auto qs = std::chrono::high_resolution_clock::now();
        omp_set_num_threads(num_threads);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int64_t i = 0; i < (int64_t)queries.size(); i++) {
            uint32_t tags_out[10];
            float dists_out[10];
            index.search_with_tags(queries[i].data(), K, L, tags_out, dists_out);
            for (size_t j = 0; j < K; j++) {
                all_results[i][j] = tags_out[j];
            }
        }
        auto qe = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(qe - qs).count();
        double qps = queries.size() / elapsed;
        
        double avg_recall = 0;
        for (size_t i = 0; i < queries.size(); i++) {
            avg_recall += compute_recall(all_results[i], groundtruth[i], K);
        }
        avg_recall /= queries.size();
        
        printf("%u\t%.4f\t\t%.0f\n", L, avg_recall, qps);
    }
}

#endif // BUILD_GREATOR || BUILD_IPDISKANN || BUILD_LMDISKANN

// ===================================================================
// MAIN
// ===================================================================
int main(int argc, char** argv) {
    std::string data_dir = "datasets/sift";
    size_t build_n = 980000;
    size_t insert_n = 20000;
    int num_threads = 48;
    
    if (argc >= 2) data_dir = argv[1];
    if (argc >= 3) build_n = std::stoull(argv[2]);
    if (argc >= 4) insert_n = std::stoull(argv[3]);
    if (argc >= 5) num_threads = std::stoi(argv[4]);
    
    std::cout << "Loading SIFT data from " << data_dir << "...\n";
    
    auto base = load_fvecs(data_dir + "/sift_base.fvecs", build_n + insert_n);
    auto queries = load_fvecs(data_dir + "/sift_query.fvecs");
    auto gt = load_ivecs(data_dir + "/sift_groundtruth.ivecs");
    
    std::cout << "Base: " << base.size() << " vectors, dim=" << base[0].size() << "\n";
    std::cout << "Queries: " << queries.size() << "\n";
    std::cout << "Ground truth: " << gt.size() << "\n";
    std::cout << "Build: " << build_n << ", Insert: " << insert_n << "\n";
    std::cout << "Threads: " << num_threads << "\n";
    std::cout << "Memory before test: " << get_memory_kb() / 1024 << " MB\n";

#ifdef BUILD_DISKANN
    test_original_diskann(base, queries, gt, build_n, insert_n, num_threads);
#endif

#if defined(BUILD_GREATOR) || defined(BUILD_IPDISKANN) || defined(BUILD_LMDISKANN)
    test_variant_diskann(base, queries, gt, build_n, insert_n, num_threads);
#endif

    std::cout << "\nMemory after test: " << get_memory_kb() / 1024 << " MB\n";
    std::cout << "Done.\n";
    
    return 0;
}
