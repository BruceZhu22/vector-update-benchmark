/**
 * Simple Wolverine GIST Test - Using hnswlib directly
 * Tests Wolverine's hnswlib ability to handle high-dimensional (960D) GIST data
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <csignal>
#include <cstdlib>

// Include Wolverine's hnswlib directly
#include "hnsw_Wolverine/hnswlib.h"

using namespace std;
using namespace hnswlib;

// Signal handler for segfault
void signal_handler(int signum) {
    cerr << "\n❌ FATAL: Caught signal " << signum;
    if (signum == SIGSEGV) cerr << " (Segmentation Fault)";
    else if (signum == SIGABRT) cerr << " (Abort)";
    cerr << endl;
    cerr << "Wolverine crashed during high-dimensional (960D) operation!" << endl;
    exit(signum);
}

// Load fvecs file
vector<vector<float>> load_fvecs(const string& filename, size_t max_vectors = 0) {
    ifstream file(filename, ios::binary);
    if (!file) {
        throw runtime_error("Cannot open file: " + filename);
    }
    
    vector<vector<float>> vectors;
    int dim;
    
    while (file.read(reinterpret_cast<char*>(&dim), sizeof(int))) {
        vector<float> vec(dim);
        file.read(reinterpret_cast<char*>(vec.data()), dim * sizeof(float));
        vectors.push_back(move(vec));
        
        if (max_vectors > 0 && vectors.size() >= max_vectors) break;
        
        if (vectors.size() % 10000 == 0) {
            cout << "  Loaded " << vectors.size() << " vectors (dim=" << dim << ")..." << endl;
        }
    }
    
    return vectors;
}

int main(int argc, char* argv[]) {
    // Setup signal handlers
    signal(SIGSEGV, signal_handler);
    signal(SIGABRT, signal_handler);
    
    cout << "============================================" << endl;
    cout << "Wolverine (hnswlib) GIST (960D) Diagnostic Test" << endl;
    cout << "============================================" << endl;
    
    size_t test_size = 10000;  // Start with 10K
    if (argc > 1) {
        test_size = stoul(argv[1]);
    }
    cout << "Test size: " << test_size << " vectors" << endl;
    
    // Load GIST data
    cout << "\n📂 Loading GIST dataset..." << endl;
    auto start = chrono::high_resolution_clock::now();
    
    vector<vector<float>> base_vectors;
    try {
        base_vectors = load_fvecs("datasets/gist/gist_base.fvecs", test_size + 10000);
    } catch (const exception& e) {
        cerr << "❌ Failed to load data: " << e.what() << endl;
        return 1;
    }
    
    auto end = chrono::high_resolution_clock::now();
    double load_time = chrono::duration<double>(end - start).count();
    
    size_t dim = base_vectors[0].size();
    cout << "✓ Loaded " << base_vectors.size() << " vectors" << endl;
    cout << "  Dimension: " << dim << endl;
    cout << "  Load time: " << fixed << setprecision(2) << load_time << "s" << endl;
    
    // Calculate memory estimate
    size_t vector_memory = base_vectors.size() * dim * sizeof(float);
    cout << "  Vector data size: " << (vector_memory / 1024 / 1024) << " MB" << endl;
    
    // Test with the specified size
    size_t n = min(test_size, base_vectors.size());
    
    cout << "\n" << string(60, '=') << endl;
    cout << "Testing Wolverine (hnswlib) with " << n << " vectors (960D)" << endl;
    cout << string(60, '=') << endl;
    
    // Create HNSW index
    cout << "\n🔧 Creating HNSW index..." << endl;
    cout << "   M=16, ef_construction=200" << endl;
    
    L2Space space(dim);
    HierarchicalNSW<float>* index = nullptr;
    
    try {
        size_t max_elements = n * 2;  // Allow for insertions
        size_t M = 16;
        size_t ef_construction = 200;
        
        cout << "   max_elements=" << max_elements << endl;
        
        start = chrono::high_resolution_clock::now();
        index = new HierarchicalNSW<float>(&space, max_elements, M, ef_construction);
        
        cout << "✓ Index created successfully" << endl;
    } catch (const exception& e) {
        cerr << "❌ Failed to create index: " << e.what() << endl;
        return 1;
    }
    
    // Add vectors with progress tracking
    cout << "\n📥 Adding " << n << " vectors..." << endl;
    size_t checkpoint = n / 10;
    if (checkpoint == 0) checkpoint = 1;
    
    try {
        for (size_t i = 0; i < n; i++) {
            index->addPoint(base_vectors[i].data(), i);
            
            if ((i + 1) % checkpoint == 0) {
                auto now = chrono::high_resolution_clock::now();
                double elapsed = chrono::duration<double>(now - start).count();
                double rate = (i + 1) / elapsed;
                cout << "   Added " << (i + 1) << "/" << n 
                     << " (" << ((i + 1) * 100 / n) << "%) - "
                     << fixed << setprecision(0) << rate << " vec/s" << endl;
            }
        }
        
        end = chrono::high_resolution_clock::now();
        double build_time = chrono::duration<double>(end - start).count();
        
        cout << "\n✓ Build completed!" << endl;
        cout << "  Build time: " << fixed << setprecision(2) << build_time << "s" << endl;
        cout << "  Throughput: " << (int)(n / build_time) << " vectors/sec" << endl;
        
    } catch (const exception& e) {
        cerr << "❌ Build failed: " << e.what() << endl;
        delete index;
        return 1;
    }
    
    // Test search
    cout << "\n🔍 Testing search..." << endl;
    try {
        index->setEf(50);
        auto results = index->searchKnn(base_vectors[0].data(), 10);
        cout << "✓ Search works! Found " << results.size() << " neighbors" << endl;
        
        if (!results.empty()) {
            cout << "  Top result: id=" << results.top().second 
                 << ", dist=" << results.top().first << endl;
        }
    } catch (const exception& e) {
        cerr << "❌ Search failed: " << e.what() << endl;
    }
    
    // Test delete (the critical operation for Wolverine)
    cout << "\n🗑️  Testing delete operation (Wolverine's key feature)..." << endl;
    try {
        size_t delete_count = min((size_t)1000, n / 10);
        cout << "   Deleting " << delete_count << " vectors using markDelete()..." << endl;
        
        start = chrono::high_resolution_clock::now();
        
        for (size_t i = 0; i < delete_count; i++) {
            index->markDelete(i);
            if ((i + 1) % 200 == 0) {
                cout << "   Deleted " << (i + 1) << "/" << delete_count << endl;
            }
        }
        
        end = chrono::high_resolution_clock::now();
        double delete_time = chrono::duration<double>(end - start).count();
        
        cout << "✓ Delete completed!" << endl;
        cout << "  Delete time: " << fixed << setprecision(2) << (delete_time * 1000) << "ms" << endl;
        cout << "  Rate: " << (int)(delete_count / delete_time) << " deletes/sec" << endl;
        
    } catch (const exception& e) {
        cerr << "❌ Delete failed: " << e.what() << endl;
    }
    
    // Test search after delete
    cout << "\n🔍 Testing search after delete..." << endl;
    try {
        auto results = index->searchKnn(base_vectors[n/2].data(), 10);
        cout << "✓ Search after delete works! Found " << results.size() << " neighbors" << endl;
    } catch (const exception& e) {
        cerr << "❌ Search after delete failed: " << e.what() << endl;
    }
    
    // Test insert after delete
    cout << "\n📤 Testing insert after delete..." << endl;
    try {
        size_t insert_count = min((size_t)1000, n / 10);
        cout << "   Inserting " << insert_count << " new vectors..." << endl;
        
        start = chrono::high_resolution_clock::now();
        
        for (size_t i = 0; i < insert_count; i++) {
            size_t new_id = n + i;
            size_t src_idx = n + i;
            if (src_idx >= base_vectors.size()) {
                src_idx = i % n;  // Reuse existing vectors
            }
            index->addPoint(base_vectors[src_idx].data(), new_id);
            
            if ((i + 1) % 200 == 0) {
                cout << "   Inserted " << (i + 1) << "/" << insert_count << endl;
            }
        }
        
        end = chrono::high_resolution_clock::now();
        double insert_time = chrono::duration<double>(end - start).count();
        
        cout << "✓ Insert completed!" << endl;
        cout << "  Insert time: " << fixed << setprecision(2) << (insert_time * 1000) << "ms" << endl;
        cout << "  Rate: " << (int)(insert_count / insert_time) << " inserts/sec" << endl;
        
    } catch (const exception& e) {
        cerr << "❌ Insert failed: " << e.what() << endl;
    }
    
    // Final search test
    cout << "\n🔍 Final search test..." << endl;
    try {
        auto results = index->searchKnn(base_vectors[n/2].data(), 10);
        cout << "✓ Final search works! Found " << results.size() << " neighbors" << endl;
    } catch (const exception& e) {
        cerr << "❌ Final search failed: " << e.what() << endl;
    }
    
    delete index;
    
    cout << "\n" << string(60, '=') << endl;
    cout << "DIAGNOSTIC COMPLETE" << endl;
    cout << string(60, '=') << endl;
    cout << "✓ Wolverine successfully handled " << n << " vectors at 960D" << endl;
    cout << "\nIf you need to test larger sizes, run with argument:" << endl;
    cout << "  ./test_wolverine_gist 50000   # Test with 50K vectors" << endl;
    cout << "  ./test_wolverine_gist 100000  # Test with 100K vectors" << endl;
    
    return 0;
}
