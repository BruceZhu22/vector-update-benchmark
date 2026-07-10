/**
 * Graph Stats Benchmark - Lightweight per-cycle memory & degree statistics
 * 
 * Only measures memory usage and graph degree stats after each update cycle.
 * No ground truth computation or query evaluation - makes it much faster.
 * 
 * Supports all 4 datasets: SIFT, GIST, Text2Image (OOD), LAION
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <iomanip>
#include <memory>
#include <unordered_map>
#include <cmath>

#include "../include/vector_index_adapter.hpp"
#include "../adapters/hnsw/hnsw_adapter.hpp"
#include "../adapters/wolverine/wolverine_adapter.hpp"
#include "../adapters/mnru/mnru_adapter.hpp"

#ifdef BUILD_GREATOR
#include "../adapters/greator/greator_adapter.hpp"
#endif
#ifdef BUILD_IPDISKANN
#include "../adapters/ipdiskann/ipdiskann_adapter.hpp"
#endif
#ifdef BUILD_LMDISKANN
#include "../adapters/lmdiskann/lmdiskann_adapter.hpp"
#endif
#ifdef BUILD_CLEANN
#include "../adapters/cleann/cleann_adapter.hpp"
#endif
#ifdef BUILD_DISKANN
#include "../adapters/diskann/diskann_adapter.hpp"
#endif

using namespace vub;

// ============================================================================
// Data Loading
// ============================================================================

std::vector<std::vector<float>> load_fvecs(const std::string& filename, int max_vectors = -1) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }
    std::vector<std::vector<float>> vectors;
    int dimension;
    int count = 0;
    while (file.read(reinterpret_cast<char*>(&dimension), sizeof(int))) {
        if (max_vectors > 0 && count >= max_vectors) break;
        std::vector<float> vec(dimension);
        if (!file.read(reinterpret_cast<char*>(vec.data()), dimension * sizeof(float))) break;
        vectors.push_back(std::move(vec));
        count++;
        if (count % 100000 == 0) {
            std::cout << "  Loaded " << count << " vectors (dim=" << dimension << ")...\n";
        }
    }
    std::cout << "  Loaded " << vectors.size() << " vectors from " << filename << "\n";
    return vectors;
}

std::vector<std::vector<float>> load_fbin(const std::string& filename, size_t max_vectors = 0) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open file: " + filename);
    
    int32_t n, d;
    file.read(reinterpret_cast<char*>(&n), sizeof(n));
    file.read(reinterpret_cast<char*>(&d), sizeof(d));
    
    size_t num_to_load = max_vectors > 0 ? std::min(static_cast<size_t>(n), max_vectors) : static_cast<size_t>(n);
    std::vector<std::vector<float>> vectors(num_to_load);
    for (size_t i = 0; i < num_to_load; ++i) {
        vectors[i].resize(d);
        file.read(reinterpret_cast<char*>(vectors[i].data()), d * sizeof(float));
        if ((i + 1) % 100000 == 0) {
            std::cout << "  Loaded " << (i + 1) << " vectors (dim=" << d << ")...\n";
        }
    }
    std::cout << "  Loaded " << vectors.size() << " vectors from " << filename << "\n";
    return vectors;
}

// ============================================================================
// Batch Delete Helper (supports all adapters)
// ============================================================================

void perform_batch_delete(VectorIndexAdapter* adapter, const std::vector<size_t>& ids_to_delete) {
    std::string algo_name = adapter->get_algorithm_name();
    bool batch_deleted = false;

    if (algo_name == "HNSW") {
        auto* a = dynamic_cast<HNSWAdapter*>(adapter);
        if (a) { a->batch_delete(ids_to_delete); batch_deleted = true; }
    } else if (algo_name == "Wolverine") {
        auto* a = dynamic_cast<WolverineAdapter*>(adapter);
        if (a) { a->batch_delete(ids_to_delete); batch_deleted = true; }
    } else if (algo_name == "MN-RU") {
        auto* a = dynamic_cast<MNRUAdapter*>(adapter);
        if (a) { a->batch_delete(ids_to_delete); batch_deleted = true; }
    }
#ifdef BUILD_GREATOR
    else if (algo_name.find("Greator") != std::string::npos) {
        auto* a = dynamic_cast<GreatorAdapter*>(adapter);
        if (a) { a->batch_delete(ids_to_delete); batch_deleted = true; }
    }
#endif
#ifdef BUILD_IPDISKANN
    else if (algo_name.find("IP-DiskANN") != std::string::npos) {
        auto* a = dynamic_cast<IPDiskANNAdapter*>(adapter);
        if (a) { a->batch_delete(ids_to_delete); batch_deleted = true; }
    }
#endif
#ifdef BUILD_LMDISKANN
    else if (algo_name.find("LM-DiskANN") != std::string::npos) {
        auto* a = dynamic_cast<LMDiskANNAdapter*>(adapter);
        if (a) { a->batch_delete(ids_to_delete); batch_deleted = true; }
    }
#endif
#ifdef BUILD_CLEANN
    else if (algo_name == "CleANN" || algo_name == "DiskANN") {
        auto* a = dynamic_cast<CleANNAdapter*>(adapter);
        if (a) { a->batch_delete(ids_to_delete); batch_deleted = true; }
    }
#endif
#ifdef BUILD_DISKANN
    else if (algo_name == "DiskANN") {
        auto* a = dynamic_cast<DiskANNAdapter*>(adapter);
        if (a) { a->batch_delete(ids_to_delete); batch_deleted = true; }
    }
#endif

    if (!batch_deleted) {
        for (size_t id : ids_to_delete) {
            adapter->delete_vector(id);
        }
    }
}

// ============================================================================
// Per-cycle statistics struct
// ============================================================================

struct CycleStats {
    int cycle;
    double delete_time_ms;
    double insert_time_ms;
    double memory_mb;
    size_t max_degree;
    double avg_degree;
    size_t min_degree;
    size_t count_low_degree;
    size_t total_nodes;
};

// ============================================================================
// Main benchmark logic - dataset-agnostic
// ============================================================================

struct DatasetConfig {
    std::string name;         // "SIFT", "GIST", "Text2Image", "LAION"
    std::string format;       // "fvecs" or "fbin"
    std::string base_path;
    std::string metric;       // "L2" or "IP"
    int dimension;
    size_t initial_size;
    size_t delete_size;
    size_t insert_size;
    size_t num_cycles;
};

void run_graph_stats_benchmark(
    const std::string& algorithm_name,
    const DatasetConfig& config,
    const std::vector<std::vector<float>>& base_vectors) {
    
    std::cout << "\n" << std::string(70, '=') << "\n";
    std::cout << "GRAPH STATS: " << algorithm_name << " on " << config.name << "\n";
    std::cout << std::string(70, '=') << "\n";

    auto adapter = AdapterFactory::instance().create_adapter(algorithm_name);
    if (!adapter) {
        std::cerr << "❌ Failed to create adapter for " << algorithm_name << "\n";
        return;
    }
    std::cout << "✓ Adapter: " << adapter->get_algorithm_name() 
              << " v" << adapter->get_algorithm_version() << "\n";

    // Set parameters
    std::unordered_map<std::string, std::string> params;
    params["ef_construction"] = "200";
    params["ef_search"] = "200";
    params["M"] = "16";
    params["max_elements"] = std::to_string(config.initial_size + config.num_cycles * config.insert_size + 100000);
    params["metric"] = config.metric;
    
    // DiskANN-specific parameters
    params["R"] = "64";
    params["L"] = "100";
    params["max_degree"] = "64";
    params["alpha"] = "1.2";
    params["num_threads"] = "32";
    params["construction_threads"] = "64";
    params["efConstruction"] = "400";
    params["max_vectors"] = std::to_string(config.initial_size + config.num_cycles * config.insert_size + 100000);

    adapter->set_parameters(params);

    // Build initial index
    std::cout << "\n🏗️  Building initial index with " << config.initial_size << " vectors...\n";
    
    Dataset dataset;
    for (size_t i = 0; i < config.initial_size; ++i) {
        dataset.add_vector(Vector(base_vectors[i]));
    }
    
    auto build_start = std::chrono::high_resolution_clock::now();
    adapter->build_index(dataset);
    auto build_end = std::chrono::high_resolution_clock::now();
    double build_time = std::chrono::duration<double>(build_end - build_start).count();
    
    std::cout << "✅ Index built in " << std::fixed << std::setprecision(2) << build_time << "s\n";

    // Initial stats
    auto init_stats = adapter->get_degree_stats();
    auto init_metrics = adapter->get_metrics();
    double init_memory = init_metrics.memory_usage_bytes / (1024.0 * 1024.0);
    
    std::cout << "Initial degree: max:" << init_stats.max_degree 
              << "  avg:" << std::fixed << std::setprecision(2) << init_stats.avg_degree 
              << "  min:" << init_stats.min_degree
              << "  count(deg<2):" << init_stats.count_low_degree << "\n";
    std::cout << "Initial memory: " << std::fixed << std::setprecision(1) << init_memory << " MB\n";

    // Store per-cycle data
    std::vector<CycleStats> all_stats;

    // Add initial stats as cycle 0
    CycleStats init_cs;
    init_cs.cycle = 0;
    init_cs.delete_time_ms = 0;
    init_cs.insert_time_ms = 0;
    init_cs.memory_mb = init_memory;
    init_cs.max_degree = init_stats.max_degree;
    init_cs.avg_degree = init_stats.avg_degree;
    init_cs.min_degree = init_stats.min_degree;
    init_cs.count_low_degree = init_stats.count_low_degree;
    init_cs.total_nodes = init_stats.total_nodes;
    all_stats.push_back(init_cs);

    // Dynamic update cycles
    std::cout << "\n🔄 Starting " << config.num_cycles << " update cycles...\n";
    
    size_t window_start = 0;
    size_t next_new_id = config.initial_size;
    
    for (size_t cycle = 1; cycle <= config.num_cycles; ++cycle) {
        std::cout << "\n--- Cycle " << cycle << "/" << config.num_cycles << " ---\n";
        
        // Delete
        std::vector<size_t> ids_to_delete;
        for (size_t i = 0; i < config.delete_size; ++i) {
            ids_to_delete.push_back(window_start + i);
        }
        
        std::cout << "Deleting " << config.delete_size << " vectors (IDs " 
                  << window_start << "-" << (window_start + config.delete_size - 1) << ")... " << std::flush;
        auto del_start = std::chrono::high_resolution_clock::now();
        perform_batch_delete(adapter.get(), ids_to_delete);
        auto del_end = std::chrono::high_resolution_clock::now();
        double del_time = std::chrono::duration<double, std::milli>(del_end - del_start).count();
        window_start += config.delete_size;
        std::cout << "Done (" << std::fixed << std::setprecision(1) << del_time << "ms)\n";
        
        // Insert
        std::cout << "Inserting " << config.insert_size << " vectors (IDs " 
                  << next_new_id << "-" << (next_new_id + config.insert_size - 1) << ")... " << std::flush;
        auto ins_start = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < config.insert_size; ++i) {
            size_t new_id = next_new_id + i;
            size_t vec_idx = new_id < base_vectors.size() ? new_id : (new_id % base_vectors.size());
            adapter->insert_vector(Vector(base_vectors[vec_idx]), new_id);
        }
        auto ins_end = std::chrono::high_resolution_clock::now();
        double ins_time = std::chrono::duration<double, std::milli>(ins_end - ins_start).count();
        next_new_id += config.insert_size;
        std::cout << "Done (" << std::fixed << std::setprecision(1) << ins_time << "ms)\n";
        
        // Collect stats (lightweight - no GT or query)
        auto degree_stats = adapter->get_degree_stats();
        auto metrics = adapter->get_metrics();
        double memory_mb = metrics.memory_usage_bytes / (1024.0 * 1024.0);
        
        CycleStats cs;
        cs.cycle = static_cast<int>(cycle);
        cs.delete_time_ms = del_time;
        cs.insert_time_ms = ins_time;
        cs.memory_mb = memory_mb;
        cs.max_degree = degree_stats.max_degree;
        cs.avg_degree = degree_stats.avg_degree;
        cs.min_degree = degree_stats.min_degree;
        cs.count_low_degree = degree_stats.count_low_degree;
        cs.total_nodes = degree_stats.total_nodes;
        all_stats.push_back(cs);
        
        std::cout << "Index degree: max:" << degree_stats.max_degree 
                  << "  avg:" << std::fixed << std::setprecision(2) << degree_stats.avg_degree 
                  << "  min:" << degree_stats.min_degree
                  << "  count(deg<2):" << degree_stats.count_low_degree << "\n";
        std::cout << "Memory: " << std::fixed << std::setprecision(1) << memory_mb << " MB\n";
    }

    // Print summary table
    std::cout << "\n" << std::string(70, '=') << "\n";
    std::cout << "SUMMARY: " << adapter->get_algorithm_name() << " on " << config.name << "\n";
    std::cout << std::string(70, '=') << "\n";
    std::cout << "Build time: " << std::fixed << std::setprecision(2) << build_time << "s\n\n";
    
    std::cout << "Cycle | Del(ms)   | Ins(ms)    | Memory(MB) | MaxDeg | AvgDeg | MinDeg | Deg<2\n";
    std::cout << "------|-----------|------------|------------|--------|--------|--------|------\n";
    for (const auto& s : all_stats) {
        std::cout << std::setw(5) << s.cycle << " | "
                  << std::setw(9) << std::fixed << std::setprecision(1) << s.delete_time_ms << " | "
                  << std::setw(10) << std::fixed << std::setprecision(1) << s.insert_time_ms << " | "
                  << std::setw(10) << std::fixed << std::setprecision(1) << s.memory_mb << " | "
                  << std::setw(6) << s.max_degree << " | "
                  << std::setw(6) << std::fixed << std::setprecision(2) << s.avg_degree << " | "
                  << std::setw(6) << s.min_degree << " | "
                  << std::setw(6) << s.count_low_degree << "\n";
    }
    std::cout << "\n";
}

// ============================================================================
// Main
// ============================================================================

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " --dataset <SIFT|GIST|T2I|LAION> [--algorithm <name|all>]\n"
              << "  --dataset <name>      Dataset to test (SIFT, GIST, T2I, LAION)\n"
              << "  --algorithm <name>    Algorithm (hnsw, wolverine, mnru, cleann, all) [default: all]\n"
              << "  --initial-size <n>    Initial index size [default: depends on dataset]\n"
              << "  --delete-size <n>     Delete per cycle [default: depends on dataset]\n"
              << "  --insert-size <n>     Insert per cycle [default: depends on dataset]\n"
              << "  --num-cycles <n>      Number of cycles [default: 10]\n";
}

int main(int argc, char* argv[]) {
    std::string dataset_name = "";
    std::string algorithm = "all";
    size_t initial_size = 0;
    size_t delete_size = 0;
    size_t insert_size = 0;
    size_t num_cycles = 10;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dataset" && i + 1 < argc) dataset_name = argv[++i];
        else if (arg == "--algorithm" && i + 1 < argc) algorithm = argv[++i];
        else if (arg == "--initial-size" && i + 1 < argc) initial_size = std::stoull(argv[++i]);
        else if (arg == "--delete-size" && i + 1 < argc) delete_size = std::stoull(argv[++i]);
        else if (arg == "--insert-size" && i + 1 < argc) insert_size = std::stoull(argv[++i]);
        else if (arg == "--num-cycles" && i + 1 < argc) num_cycles = std::stoull(argv[++i]);
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
    }
    
    if (dataset_name.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    // Uppercase dataset name
    std::transform(dataset_name.begin(), dataset_name.end(), dataset_name.begin(), ::toupper);

    // Configure dataset
    DatasetConfig config;
    
    if (dataset_name == "SIFT") {
        config.name = "SIFT1M";
        config.format = "fvecs";
        config.base_path = "datasets/sift/sift_base.fvecs";
        config.metric = "L2";
        config.dimension = 128;
        config.initial_size = initial_size > 0 ? initial_size : 900000;
        config.delete_size = delete_size > 0 ? delete_size : 50000;
        config.insert_size = insert_size > 0 ? insert_size : 50000;
        config.num_cycles = num_cycles;
    } else if (dataset_name == "GIST") {
        config.name = "GIST1M";
        config.format = "fvecs";
        config.base_path = "datasets/gist/gist_base.fvecs";
        config.metric = "L2";
        config.dimension = 960;
        config.initial_size = initial_size > 0 ? initial_size : 900000;
        config.delete_size = delete_size > 0 ? delete_size : 50000;
        config.insert_size = insert_size > 0 ? insert_size : 50000;
        config.num_cycles = num_cycles;
    // } else if (dataset_name == "T2I" || dataset_name == "OOD" || dataset_name == "TEXT2IMAGE") {
    //     config.name = "Text2Image";
    //     config.format = "fbin";
    //     config.base_path = "datasets/text2image/base.10M.fbin";
    //     config.metric = "IP";
    //     config.dimension = 200;
    //     config.initial_size = initial_size > 0 ? initial_size : 1000000;
    //     config.delete_size = delete_size > 0 ? delete_size : 100000;
    //     config.insert_size = insert_size > 0 ? insert_size : 100000;
    //     config.num_cycles = num_cycles;
    } else if (dataset_name == "LAION") {
        config.name = "LAION1M";
        config.format = "fbin";
        config.base_path = "/data/share/users/pqyin/data/laion400m/base.10M.fbin";
        config.metric = "L2";
        config.dimension = 512;
        config.initial_size = initial_size > 0 ? initial_size : 1000000;
        config.delete_size = delete_size > 0 ? delete_size : 100000;
        config.insert_size = insert_size > 0 ? insert_size : 100000;
        config.num_cycles = num_cycles;
    } else {
        std::cerr << "Unknown dataset: " << dataset_name << "\n";
        print_usage(argv[0]);
        return 1;
    }

    size_t total_needed = config.initial_size + config.num_cycles * config.insert_size;

    std::cout << "============================================\n";
    std::cout << "Graph Stats Benchmark (Lightweight)\n";
    std::cout << "============================================\n";
    std::cout << "Dataset: " << config.name << " (" << config.metric << ")\n";
    std::cout << "Base path: " << config.base_path << "\n";
    std::cout << "Initial size: " << config.initial_size << "\n";
    std::cout << "Delete/Insert per cycle: " << config.delete_size << "/" << config.insert_size << "\n";
    std::cout << "Cycles: " << config.num_cycles << "\n";
    std::cout << "Total vectors needed: " << total_needed << "\n";
    std::cout << "============================================\n";

    // Load data
    std::cout << "\n📂 Loading dataset...\n";
    std::vector<std::vector<float>> base_vectors;
    
    if (config.format == "fvecs") {
        base_vectors = load_fvecs(config.base_path);
    } else {
        base_vectors = load_fbin(config.base_path, total_needed);
    }
    
    if (base_vectors.size() < config.initial_size) {
        std::cerr << "❌ Not enough vectors for initial index! Have " << base_vectors.size() 
                  << ", need " << config.initial_size << "\n";
        return 1;
    }
    
    std::cout << "  Total vectors available: " << base_vectors.size() 
              << " (will wrap around if needed for insert)\n";

    // Determine algorithms to test
    // Note: Testing remaining algorithms (greator, ipdiskann, lmdiskann, diskann)
    // Already tested: hnsw, wolverine, mnru, cleann
    std::vector<std::string> algorithms_to_test;
    if (algorithm == "all") {
        // Only test remaining untested algorithms
        algorithms_to_test = {};
#ifdef BUILD_GREATOR
        algorithms_to_test.push_back("greator");
#endif
#ifdef BUILD_IPDISKANN
        algorithms_to_test.push_back("ipdiskann");
#endif
#ifdef BUILD_LMDISKANN
        algorithms_to_test.push_back("lmdiskann");
#endif
#ifdef BUILD_DISKANN
        algorithms_to_test.push_back("diskann");
#endif
        
        // If no DiskANN variants available, fall back to already tested ones for verification
        if (algorithms_to_test.empty()) {
            std::cout << "⚠️  No remaining untested algorithms in current build configuration\n";
            std::cout << "   Add one of: hnsw, wolverine, mnru for re-testing\n";
            algorithms_to_test = {"hnsw"};
        }
    } else {
        algorithms_to_test = {algorithm};
    }

    std::cout << "\nAlgorithms to test: ";
    for (const auto& a : algorithms_to_test) std::cout << a << " ";
    std::cout << "\n";

    // Run for each algorithm
    for (const auto& algo : algorithms_to_test) {
        try {
            run_graph_stats_benchmark(algo, config, base_vectors);
        } catch (const std::exception& e) {
            std::cerr << "❌ Error testing " << algo << ": " << e.what() << "\n";
        }
    }

    std::cout << "\n✅ Graph Stats Benchmark completed!\n";
    return 0;
}
