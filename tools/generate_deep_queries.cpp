/**
 * Generate DEEP10M Query File
 * 
 * Samples queries from DEEP1B base file for benchmark use
 * Output: query file in fbin format
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <algorithm>
#include <cstring>

void generate_queries(const std::string& base_file, 
                     const std::string& output_file,
                     int num_queries = 1000,
                     int sample_from = 10000000) {
    
    std::cout << "Generating " << num_queries << " queries from " << base_file << "...\n";
    
    // Read base file header
    std::ifstream base(base_file, std::ios::binary);
    if (!base) {
        throw std::runtime_error("Cannot open base file: " + base_file);
    }
    
    int32_t n, d;
    base.read(reinterpret_cast<char*>(&n), sizeof(n));
    base.read(reinterpret_cast<char*>(&d), sizeof(d));
    
    std::cout << "Base file: " << n << " vectors, " << d << " dimensions\n";
    
    if (sample_from > n) {
        sample_from = n;
        std::cout << "Warning: sample_from reduced to " << sample_from << "\n";
    }
    
    // Generate random indices
    std::mt19937 rng(42);  // Fixed seed for reproducibility
    std::uniform_int_distribution<int> dist(0, sample_from - 1);
    
    std::vector<int> indices(num_queries);
    for (int i = 0; i < num_queries; ++i) {
        indices[i] = dist(rng);
    }
    std::sort(indices.begin(), indices.end());
    
    std::cout << "Selected " << num_queries << " random indices from [0, " << sample_from << ")\n";
    
    // Read selected vectors
    std::vector<std::vector<float>> queries;
    queries.reserve(num_queries);
    
    int current_idx = 0;
    int next_target_idx = 0;
    
    for (int i = 0; i < num_queries; ++i) {
        int target_idx = indices[i];
        
        // Skip to target index
        while (current_idx < target_idx) {
            base.seekg(d * sizeof(float), std::ios::cur);
            current_idx++;
        }
        
        // Read vector
        std::vector<float> vec(d);
        base.read(reinterpret_cast<char*>(vec.data()), d * sizeof(float));
        queries.push_back(std::move(vec));
        current_idx++;
        
        if ((i + 1) % 100 == 0) {
            std::cout << "  Read " << (i + 1) << " queries...\n";
        }
    }
    
    base.close();
    
    std::cout << "✓ Read " << queries.size() << " query vectors\n";
    
    // Write query file
    std::cout << "Writing query file to " << output_file << "...\n";
    
    std::ofstream out(output_file, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot create output file: " + output_file);
    }
    
    int32_t out_n = num_queries;
    int32_t out_d = d;
    out.write(reinterpret_cast<const char*>(&out_n), sizeof(out_n));
    out.write(reinterpret_cast<const char*>(&out_d), sizeof(out_d));
    
    for (const auto& vec : queries) {
        out.write(reinterpret_cast<const char*>(vec.data()), vec.size() * sizeof(float));
    }
    
    out.close();
    
    std::cout << "✅ Query file created: " << output_file << "\n";
    std::cout << "   " << num_queries << " vectors × " << d << " dimensions\n";
}

int main(int argc, char* argv[]) {
    std::string base_file = "/data/share/users/pqyin/data/deep/base.1B.fbin";
    std::string output_file = "datasets/deep10M/query.1K.fbin";
    int num_queries = 1000;
    int sample_from = 10000000;  // Sample from first 10M
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--base" && i + 1 < argc) {
            base_file = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_file = argv[++i];
        } else if (arg == "--num-queries" && i + 1 < argc) {
            num_queries = std::stoi(argv[++i]);
        } else if (arg == "--sample-from" && i + 1 < argc) {
            sample_from = std::stoi(argv[++i]);
        } else if (arg == "--help") {
            std::cout << "Generate DEEP10M Query File\n";
            std::cout << "Usage: " << argv[0] << " [options]\n";
            std::cout << "Options:\n";
            std::cout << "  --base <file>         Base file path (default: /data/share/users/pqyin/data/deep/base.1B.fbin)\n";
            std::cout << "  --output <file>       Output query file (default: datasets/deep10M/query.1K.fbin)\n";
            std::cout << "  --num-queries <n>     Number of queries (default: 1000)\n";
            std::cout << "  --sample-from <n>     Sample from first N vectors (default: 10000000)\n";
            return 0;
        }
    }
    
    try {
        generate_queries(base_file, output_file, num_queries, sample_from);
    } catch (const std::exception& e) {
        std::cerr << "❌ Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
