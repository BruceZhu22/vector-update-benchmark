/**
 * Minimal debugging test: insert a few DEEP vectors into HNSW and search.
 */
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include "../algorithms/hnswlib/hnswlib/hnswlib.h"

int main() {
    // Load first 1000 vectors from DEEP1B
    const char* path = "/data/share/users/pqyin/data/deep/base.1B.fbin";
    std::ifstream file(path, std::ios::binary);
    if (!file) { std::cerr << "Cannot open " << path << "\n"; return 1; }
    
    int32_t n_file, dim;
    file.read(reinterpret_cast<char*>(&n_file), 4);
    file.read(reinterpret_cast<char*>(&dim), 4);
    std::cout << "File: n=" << n_file << " dim=" << dim << "\n";
    
    size_t N = 1000;
    std::vector<float> data(N * dim);
    file.read(reinterpret_cast<char*>(data.data()), N * dim * sizeof(float));
    
    std::cout << "Vec[0] first 5: ";
    for (int i = 0; i < 5; i++) std::cout << data[i] << " ";
    std::cout << "\n";
    
    // Build HNSW index
    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, N * 2, 16, 200);
    
    // Add first vector single-threaded (required by hnswlib)
    index.addPoint(data.data(), 0);
    for (size_t i = 1; i < N; i++) {
        index.addPoint(data.data() + i * dim, i);
    }
    
    std::cout << "Built HNSW with " << N << " vectors\n";
    
    // Search for vector 0 - should find itself
    index.setEf(100);
    auto result = index.searchKnn(data.data(), 10);
    
    std::cout << "Search for vec[0], top results:\n";
    std::vector<std::pair<float, size_t>> results;
    while (!result.empty()) {
        auto [dist, label] = result.top();
        result.pop();
        results.push_back({dist, label});
    }
    // Reverse to get closest first
    std::reverse(results.begin(), results.end());
    for (auto& [dist, label] : results) {
        std::cout << "  ID=" << label << " dist=" << dist << "\n";
    }
    
    // Manual L2 distance check
    float manual_dist_00 = 0;
    for (int d = 0; d < dim; d++) {
        float diff = data[d] - data[d];
        manual_dist_00 += diff * diff;
    }
    std::cout << "Manual L2sq(vec0, vec0) = " << manual_dist_00 << "\n";
    
    float manual_dist_01 = 0;
    for (int d = 0; d < dim; d++) {
        float diff = data[d] - data[dim + d];
        manual_dist_01 += diff * diff;
    }
    std::cout << "Manual L2sq(vec0, vec1) = " << manual_dist_01 << "\n";
    
    // Also check stored data
    char* stored_ptr = index.getDataByInternalId(0);
    float* stored_data = (float*)stored_ptr;
    std::cout << "Stored vec[0] first 5: ";
    for (int i = 0; i < 5; i++) std::cout << stored_data[i] << " ";
    std::cout << "\n";
    
    bool match = true;
    for (int d = 0; d < dim; d++) {
        if (stored_data[d] != data[d]) {
            std::cout << "MISMATCH at dim " << d << ": stored=" << stored_data[d] 
                      << " orig=" << data[d] << "\n";
            match = false;
            break;
        }
    }
    if (match) std::cout << "Stored data matches original!\n";
    
    // Now test with 10M scale (large max_elements) 
    std::cout << "\n--- Test with large max_elements (20M) ---\n";
    hnswlib::HierarchicalNSW<float> index2(&space, 20000000, 16, 200);
    index2.addPoint(data.data(), 0);
    for (size_t i = 1; i < N; i++) {
        index2.addPoint(data.data() + i * dim, i);
    }
    
    index2.setEf(100);
    auto result2 = index2.searchKnn(data.data(), 10);
    std::cout << "Search for vec[0] (large index), top results:\n";
    results.clear();
    while (!result2.empty()) {
        auto [dist, label] = result2.top();
        result2.pop();
        results.push_back({dist, label});
    }
    std::reverse(results.begin(), results.end());
    for (auto& [dist, label] : results) {
        std::cout << "  ID=" << label << " dist=" << dist << "\n";
    }
    
    // Check stored data in large index
    stored_ptr = index2.getDataByInternalId(0);
    stored_data = (float*)stored_ptr;
    std::cout << "Stored vec[0] first 5 (large): ";
    for (int i = 0; i < 5; i++) std::cout << stored_data[i] << " ";
    std::cout << "\n";
    
    return 0;
}
