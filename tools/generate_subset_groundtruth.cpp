// Generate ground truth for a subset of SIFT dataset
#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <algorithm>
#include <cmath>
#include <string>

// Read fvecs file
std::vector<std::vector<float>> read_fvecs(const std::string& filename, size_t max_count = 0) {
    std::ifstream input(filename, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    
    std::vector<std::vector<float>> vectors;
    size_t count = 0;
    
    while (input && (max_count == 0 || count < max_count)) {
        int32_t dim;
        input.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));
        if (!input) break;
        
        std::vector<float> vec(dim);
        input.read(reinterpret_cast<char*>(vec.data()), dim * sizeof(float));
        if (!input) break;
        
        vectors.push_back(std::move(vec));
        count++;
    }
    
    std::cout << "Read " << vectors.size() << " vectors from " << filename << std::endl;
    return vectors;
}

// Write ivecs file
void write_ivecs(const std::string& filename, const std::vector<std::vector<int32_t>>& data) {
    std::ofstream output(filename, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Cannot create file: " + filename);
    }
    
    for (const auto& vec : data) {
        int32_t dim = vec.size();
        output.write(reinterpret_cast<const char*>(&dim), sizeof(int32_t));
        output.write(reinterpret_cast<const char*>(vec.data()), dim * sizeof(int32_t));
    }
    
    std::cout << "Wrote " << data.size() << " ground truth vectors to " << filename << std::endl;
}

// Compute L2 distance
float l2_distance(const std::vector<float>& a, const std::vector<float>& b) {
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum; // Return squared distance (no sqrt needed for comparison)
}

// Find k nearest neighbors
std::vector<int32_t> find_knn(const std::vector<float>& query, 
                               const std::vector<std::vector<float>>& base_vectors,
                               size_t k) {
    // Use max-heap to keep top k smallest distances
    using pair_t = std::pair<float, int32_t>; // (distance, id)
    std::priority_queue<pair_t> heap;
    
    for (size_t i = 0; i < base_vectors.size(); i++) {
        float dist = l2_distance(query, base_vectors[i]);
        
        if (heap.size() < k) {
            heap.push({dist, static_cast<int32_t>(i)});
        } else if (dist < heap.top().first) {
            heap.pop();
            heap.push({dist, static_cast<int32_t>(i)});
        }
    }
    
    // Extract neighbors in descending order of distance, then reverse
    std::vector<int32_t> neighbors;
    neighbors.reserve(k);
    while (!heap.empty()) {
        neighbors.push_back(heap.top().second);
        heap.pop();
    }
    std::reverse(neighbors.begin(), neighbors.end()); // Closest first
    
    return neighbors;
}

int main(int argc, char* argv[]) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0] 
                  << " <base.fvecs> <query.fvecs> <output.ivecs> <num_base> <k>" << std::endl;
        std::cerr << "Example: " << argv[0] 
                  << " datasets/sift/sift_base.fvecs datasets/sift/sift_query.fvecs datasets/sift/sift_groundtruth_10k.ivecs 10000 10" 
                  << std::endl;
        return 1;
    }
    
    std::string base_file = argv[1];
    std::string query_file = argv[2];
    std::string output_file = argv[3];
    size_t num_base = std::stoull(argv[4]);
    size_t k = std::stoull(argv[5]);
    
    std::cout << "Generating ground truth for subset:" << std::endl;
    std::cout << "  Base vectors: " << num_base << std::endl;
    std::cout << "  K neighbors: " << k << std::endl;
    
    // Read data
    auto base_vectors = read_fvecs(base_file, num_base);
    auto query_vectors = read_fvecs(query_file);
    
    if (base_vectors.empty() || query_vectors.empty()) {
        std::cerr << "Error: No vectors loaded" << std::endl;
        return 1;
    }
    
    std::cout << "Computing ground truth..." << std::endl;
    
    // Compute ground truth for each query
    std::vector<std::vector<int32_t>> ground_truth;
    ground_truth.reserve(query_vectors.size());
    
    for (size_t i = 0; i < query_vectors.size(); i++) {
        if ((i + 1) % 10 == 0) {
            std::cout << "  Processed " << (i + 1) << "/" << query_vectors.size() << " queries" << std::endl;
        }
        
        auto neighbors = find_knn(query_vectors[i], base_vectors, k);
        ground_truth.push_back(neighbors);
    }
    
    // Write output
    write_ivecs(output_file, ground_truth);
    
    std::cout << "Done!" << std::endl;
    return 0;
}
