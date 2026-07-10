// Minimal test to isolate recall=0 issue with HNSW on DEEP vectors
// Tests both: (1) direct hnswlib API, (2) via adapter
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <cstring>
#include <chrono>

#include "../algorithms/hnswlib/hnswlib/hnswlib.h"
#include "vector_index_adapter.hpp"

// Load first N vectors from fbin file
struct FlatData {
    std::vector<float> data;
    size_t n, dim;
    const float* row(size_t i) const { return data.data() + i * dim; }
};

FlatData load_fbin(const std::string& path, size_t max_n) {
    FlatData fd;
    std::ifstream f(path, std::ios::binary);
    uint32_t n_total, d;
    f.read((char*)&n_total, 4);
    f.read((char*)&d, 4);
    fd.dim = d;
    fd.n = std::min((size_t)n_total, max_n);
    fd.data.resize(fd.n * fd.dim);
    f.read((char*)fd.data.data(), fd.n * fd.dim * sizeof(float));
    std::cout << "Loaded " << fd.n << " vectors, dim=" << fd.dim << " from " << path << "\n";
    return fd;
}

void test_direct_hnswlib(const FlatData& data) {
    std::cout << "\n===== TEST 1: Direct hnswlib API =====\n";
    
    size_t M = 16;
    size_t ef_construction = 200;
    
    hnswlib::L2Space space(data.dim);
    hnswlib::HierarchicalNSW<float> index(&space, data.n * 2, M, ef_construction);
    
    // Single-threaded insert
    for (size_t i = 0; i < data.n; i++) {
        index.addPoint(data.row(i), i);
    }
    std::cout << "Built index with " << data.n << " vectors (single-threaded)\n";
    
    // Search for vector 0
    index.setEf(200);
    auto result = index.searchKnn(data.row(0), 10);
    
    std::cout << "Query=vector[0], results:\n";
    std::vector<std::pair<float, size_t>> sorted_results;
    while (!result.empty()) {
        sorted_results.push_back({result.top().first, result.top().second});
        result.pop();
    }
    std::reverse(sorted_results.begin(), sorted_results.end());
    
    bool found_self = false;
    for (auto& [dist, id] : sorted_results) {
        std::cout << "  ID=" << id << " dist=" << dist;
        if (id == 0) { std::cout << " <-- SELF"; found_self = true; }
        std::cout << "\n";
    }
    std::cout << "Self-match found: " << (found_self ? "YES" : "NO") << "\n";
    
    // Also test vector 100, 1000
    for (size_t qid : {(size_t)100, (size_t)1000}) {
        if (qid >= data.n) continue;
        auto r = index.searchKnn(data.row(qid), 1);
        bool ok = (!r.empty() && r.top().second == qid);
        std::cout << "Query=vector[" << qid << "]: top-1 ID=" << r.top().second 
                  << " dist=" << r.top().first << " self=" << (ok ? "YES" : "NO") << "\n";
    }
}

void test_direct_hnswlib_parallel(const FlatData& data) {
    std::cout << "\n===== TEST 2: Direct hnswlib API (parallel build, 96 threads) =====\n";
    
    size_t M = 16;
    size_t ef_construction = 200;
    
    hnswlib::L2Space space(data.dim);
    hnswlib::HierarchicalNSW<float> index(&space, data.n * 2, M, ef_construction);
    
    // First vector single-threaded
    index.addPoint(data.row(0), 0);
    
    // Remaining parallel
    #pragma omp parallel for schedule(dynamic) num_threads(96)
    for (size_t i = 1; i < data.n; i++) {
        index.addPoint(data.row(i), i);
    }
    std::cout << "Built index with " << data.n << " vectors (parallel, 96 threads)\n";
    
    // Search for vector 0
    index.setEf(200);
    auto result = index.searchKnn(data.row(0), 10);
    
    std::cout << "Query=vector[0], results:\n";
    std::vector<std::pair<float, size_t>> sorted_results;
    while (!result.empty()) {
        sorted_results.push_back({result.top().first, result.top().second});
        result.pop();
    }
    std::reverse(sorted_results.begin(), sorted_results.end());
    
    bool found_self = false;
    for (auto& [dist, id] : sorted_results) {
        std::cout << "  ID=" << id << " dist=" << dist;
        if (id == 0) { std::cout << " <-- SELF"; found_self = true; }
        std::cout << "\n";
    }
    std::cout << "Self-match found: " << (found_self ? "YES" : "NO") << "\n";
}

void test_via_adapter(const FlatData& data) {
    std::cout << "\n===== TEST 3: Via HNSW Adapter =====\n";
    
    auto adapter = vub::AdapterFactory::instance().create_adapter("hnsw");
    if (!adapter) {
        std::cout << "Cannot create HNSW adapter!\n";
        return;
    }
    
    std::unordered_map<std::string, std::string> params;
    params["M"] = "16";
    params["ef_construction"] = "200";
    params["ef_search"] = "200";
    params["max_elements"] = std::to_string(data.n * 2);
    params["metric"] = "L2";
    adapter->set_parameters(params);
    
    // Build via Dataset
    vub::Dataset dataset;
    for (size_t i = 0; i < data.n; i++) {
        dataset.add_vector(vub::Vector(std::vector<float>(data.row(i), data.row(i) + data.dim)));
    }
    
    adapter->build_index(dataset);
    std::cout << "Built index via adapter with " << data.n << " vectors\n";
    
    // Search for vector 0
    adapter->set_ef_search(200);
    vub::Vector q(std::vector<float>(data.row(0), data.row(0) + data.dim));
    auto sr = adapter->search(q, 10);
    
    std::cout << "Query=vector[0], results:\n";
    bool found_self = false;
    for (size_t j = 0; j < sr.neighbors.size(); j++) {
        std::cout << "  ID=" << sr.neighbors[j] << " dist=" << sr.distances[j];
        // Compute manual L2
        float manual_dist = 0;
        for (size_t d = 0; d < data.dim; d++) {
            float diff = data.row(0)[d] - data.row(sr.neighbors[j])[d];
            manual_dist += diff * diff;
        }
        std::cout << " manual_L2=" << manual_dist;
        if (sr.neighbors[j] == 0) { std::cout << " <-- SELF"; found_self = true; }
        std::cout << "\n";
    }
    std::cout << "Self-match found: " << (found_self ? "YES" : "NO") << "\n";
    
    // Check data stored in hnswlib vs original
    std::cout << "\nData integrity check:\n";
    std::cout << "  Original base[0] first 5: ";
    for (int d = 0; d < 5; d++) std::cout << data.row(0)[d] << " ";
    std::cout << "\n";
    std::cout << "  Query vector first 5:     ";
    for (int d = 0; d < 5; d++) std::cout << q.data()[d] << " ";
    std::cout << "\n";
}

void test_via_adapter_10M(const FlatData& data) {
    std::cout << "\n===== TEST 4: Via HNSW Adapter (10M scale) =====\n";
    
    auto adapter = vub::AdapterFactory::instance().create_adapter("hnsw");
    if (!adapter) {
        std::cout << "Cannot create HNSW adapter!\n";
        return;
    }
    
    std::unordered_map<std::string, std::string> params;
    params["M"] = "16";
    params["ef_construction"] = "200";
    params["ef_search"] = "200";
    params["max_elements"] = "16000000";
    params["metric"] = "L2";
    adapter->set_parameters(params);
    
    // Build via Dataset
    vub::Dataset dataset;
    for (size_t i = 0; i < data.n; i++) {
        dataset.add_vector(vub::Vector(std::vector<float>(data.row(i), data.row(i) + data.dim)));
        if ((i + 1) % 2000000 == 0) std::cout << "  Prepared " << (i+1)/1000000 << "M vectors\n";
    }
    
    auto t0 = std::chrono::high_resolution_clock::now();
    adapter->build_index(dataset);
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Built index via adapter with " << data.n << " vectors in " << sec << "s\n";
    
    // Search for vector 0
    adapter->set_ef_search(500);
    vub::Vector q(std::vector<float>(data.row(0), data.row(0) + data.dim));
    auto sr = adapter->search(q, 10);
    
    std::cout << "Query=vector[0] (ef=500), results:\n";
    bool found_self = false;
    for (size_t j = 0; j < sr.neighbors.size(); j++) {
        std::cout << "  ID=" << sr.neighbors[j] << " dist=" << sr.distances[j];
        if (sr.neighbors[j] < data.n) {
            float manual_dist = 0;
            for (size_t d = 0; d < data.dim; d++) {
                float diff = data.row(0)[d] - data.row(sr.neighbors[j])[d];
                manual_dist += diff * diff;
            }
            std::cout << " manual_L2=" << manual_dist;
        }
        if (sr.neighbors[j] == 0) { std::cout << " <-- SELF"; found_self = true; }
        std::cout << "\n";
    }
    std::cout << "Self-match found: " << (found_self ? "YES" : "NO") << "\n";
    
    // Test 5 random queries
    std::cout << "\nRandom query checks:\n";
    for (size_t qid : {(size_t)0, (size_t)100, (size_t)999, (size_t)5000, (size_t)999999}) {
        if (qid >= data.n) continue;
        vub::Vector qq(std::vector<float>(data.row(qid), data.row(qid) + data.dim));
        auto r = adapter->search(qq, 1);
        bool ok = (!r.neighbors.empty() && r.neighbors[0] == qid);
        std::cout << "  query[" << qid << "]: top-1=" << r.neighbors[0] 
                  << " dist=" << r.distances[0] << " self=" << (ok ? "YES" : "NO") << "\n";
    }
}

void test_direct_hnswlib_10M(const FlatData& data) {
    std::cout << "\n===== TEST 5: Direct hnswlib 10M (parallel, 96 threads) =====\n";
    
    size_t M = 16;
    size_t ef_construction = 200;
    size_t max_el = data.n * 2;
    
    hnswlib::L2Space space(data.dim);
    auto* index = new hnswlib::HierarchicalNSW<float>(&space, max_el, M, ef_construction);
    
    // First vector single-threaded
    index->addPoint(data.row(0), 0);
    
    auto t0 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for schedule(dynamic) num_threads(96)
    for (size_t i = 1; i < data.n; i++) {
        index->addPoint(data.row(i), i);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Built in " << sec << "s, max_level=" << index->maxlevel_ 
              << " entry_point=" << index->enterpoint_node_ 
              << " cur_elements=" << index->cur_element_count << "\n";
    
    // Check entry point data
    std::cout << "\nEntry point analysis:\n";
    size_t ep = index->enterpoint_node_;
    float* ep_data = (float*)index->getDataByInternalId(ep);
    std::cout << "  EP node " << ep << " label=" << index->getExternalLabel(ep) << "\n";
    std::cout << "  EP stored data first 5: ";
    for (int d = 0; d < 5; d++) std::cout << ep_data[d] << " ";
    std::cout << "\n";
    std::cout << "  Original base[" << ep << "] first 5: ";
    for (int d = 0; d < 5; d++) std::cout << data.row(ep)[d] << " ";
    std::cout << "\n";
    
    // Check vector 0 stored data
    float* v0_data = (float*)index->getDataByInternalId(0);
    std::cout << "\nVector 0 analysis:\n";
    std::cout << "  Stored data first 5: ";
    for (int d = 0; d < 5; d++) std::cout << v0_data[d] << " ";
    std::cout << "\n";
    std::cout << "  Original first 5:    ";
    for (int d = 0; d < 5; d++) std::cout << data.row(0)[d] << " ";
    std::cout << "\n";
    
    // Compute distance between query(base[0]) and stored vector 0
    float dist_v0 = 0;
    for (size_t d = 0; d < data.dim; d++) {
        float diff = data.row(0)[d] - v0_data[d];
        dist_v0 += diff * diff;
    }
    std::cout << "  L2 dist(query, stored_v0) = " << dist_v0 << "\n";
    
    // Check connections of vector 0 at level 0
    int* ll0 = (int*)index->get_linklist0(0);
    int count = *ll0;
    std::cout << "  Vector 0 level-0 connections: count=" << count << "\n";
    if (count > 0) {
        unsigned int* links = (unsigned int*)(ll0 + 1);
        std::cout << "  First 5 neighbors: ";
        for (int i = 0; i < std::min(count, 5); i++) std::cout << links[i] << " ";
        std::cout << "\n";
    }
    
    // Now search
    index->setEf(500);
    auto result = index->searchKnn(data.row(0), 10);
    
    std::cout << "\nSearch for vector[0] (ef=500):\n";
    std::vector<std::pair<float, size_t>> sorted_results;
    while (!result.empty()) {
        sorted_results.push_back({result.top().first, result.top().second});
        result.pop();
    }
    std::reverse(sorted_results.begin(), sorted_results.end());
    
    bool found_self = false;
    for (auto& [dist, id] : sorted_results) {
        std::cout << "  ID=" << id << " dist=" << dist;
        // Also check stored data for this ID
        float* stored = (float*)index->getDataByInternalId(id);
        float manual_dist = 0;
        for (size_t d = 0; d < data.dim; d++) {
            float diff = data.row(0)[d] - stored[d];
            manual_dist += diff * diff;
        }
        std::cout << " stored_L2=" << manual_dist;
        // Compare stored vs original
        bool data_match = true;
        for (size_t d = 0; d < data.dim; d++) {
            if (stored[d] != data.row(id)[d]) { data_match = false; break; }
        }
        std::cout << " data_ok=" << (data_match ? "YES" : "NO");
        if (id == 0) { std::cout << " <-- SELF"; found_self = true; }
        std::cout << "\n";
    }
    std::cout << "Self-match found: " << (found_self ? "YES" : "NO") << "\n";
    
    // Try with very large ef to check graph connectivity
    std::cout << "\nTrying large ef values:\n";
    for (size_t ef : {(size_t)5000, (size_t)50000, (size_t)500000}) {
        index->setEf(ef);
        auto r = index->searchKnn(data.row(0), 1);
        size_t top_id = r.top().second;
        float top_dist = r.top().first;
        std::cout << "  ef=" << ef << ": top-1 ID=" << top_id << " dist=" << top_dist 
                  << " self=" << (top_id == 0 ? "YES" : "NO") << "\n";
    }
    
    // Check level distribution
    std::cout << "\nLevel distribution:\n";
    std::vector<int> level_counts(10, 0);
    for (size_t i = 0; i < data.n; i++) {
        int lvl = index->element_levels_[i];
        if (lvl < 10) level_counts[lvl]++;
    }
    for (int l = 0; l < 10; l++) {
        if (level_counts[l] > 0) 
            std::cout << "  Level " << l << ": " << level_counts[l] << " nodes\n";
    }
    
    // Manual upper-level trace for query=base[0]
    std::cout << "\nManual upper-level trace:\n";
    {
        tableint currObj = index->enterpoint_node_;
        float curdist = 0;
        for (size_t d = 0; d < data.dim; d++) {
            float diff = data.row(0)[d] - ((float*)index->getDataByInternalId(currObj))[d];
            curdist += diff * diff;
        }
        std::cout << "  Start: node=" << currObj << " dist=" << curdist << "\n";
        
        for (int level = index->maxlevel_; level > 0; level--) {
            bool changed = true;
            int steps = 0;
            while (changed) {
                changed = false;
                int* ll = (int*)index->get_linklist(currObj, level);
                int sz = *ll;
                unsigned int* links = (unsigned int*)(ll + 1);
                
                for (int i = 0; i < sz; i++) {
                    unsigned int cand = links[i];
                    float d = 0;
                    for (size_t dd = 0; dd < data.dim; dd++) {
                        float diff = data.row(0)[dd] - ((float*)index->getDataByInternalId(cand))[dd];
                        d += diff * diff;
                    }
                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
                steps++;
            }
            std::cout << "  Level " << level << ": node=" << currObj 
                      << " (label=" << index->getExternalLabel(currObj) << ")"
                      << " dist=" << curdist << " steps=" << steps 
                      << " neighbors=" << *(int*)index->get_linklist(currObj, level) << "\n";
        }
        std::cout << "  Final node for level-0 search: " << currObj 
                  << " dist=" << curdist << "\n";
    }
    
    delete index;
}

int main(int argc, char** argv) {
    std::string base_path = "/data/share/users/pqyin/data/deep/base.1B.fbin";
    
    // Test 1-3: Small data (10K vectors)
    {
        auto data = load_fbin(base_path, 10000);
        test_direct_hnswlib(data);
        test_direct_hnswlib_parallel(data);
        test_via_adapter(data);
    }
    
    // Test 4-5: Full 10M scale (optional, pass --full)
    if (argc > 1 && std::string(argv[1]) == "--full") {
        auto data = load_fbin(base_path, 10000000);
        test_direct_hnswlib_10M(data);  // Direct hnswlib first
        test_via_adapter_10M(data);
    }
    
    return 0;
}
