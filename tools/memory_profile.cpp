/**
 * memory_profile.cpp — Lean memory profiling tool
 *
 * Builds, inserts, and deletes vectors at 50K scale, measuring
 * VmRSS after each step. No search/recall/GT overhead.
 *
 * Two modes:
 *   static  — Build fresh indices at 5 different sizes (10K–50K), report RSS each time.
 *   dynamic — Build 25K → insert to 50K → delete to 25K, track RSS at each step.
 *
 * Usage:
 *   ./memory_profile --algorithm hnsw [--mode static|dynamic] [--tight]
 *   ./memory_profile --algorithm greator --mode dynamic --tight
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include <algorithm>
#include <iomanip>
#include <set>
#include <memory>
#include <cstring>
#include <cstdio>
#include <numeric>
#include <unordered_map>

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
#ifdef BUILD_DISKANN
#include "../adapters/diskann/diskann_adapter.hpp"
#endif
#ifdef BUILD_CLEANN
#include "../adapters/cleann/cleann_adapter.hpp"
#endif

using namespace vub;

// ===================================================================
// Memory measurement
// ===================================================================

static size_t get_vmrss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            size_t kb = 0;
            std::sscanf(line.c_str(), "VmRSS: %zu kB", &kb);
            return kb;
        }
    }
    return 0;
}

static double vmrss_mb() { return get_vmrss_kb() / 1024.0; }

// ===================================================================
// Data loading
// ===================================================================

static std::vector<std::vector<float>> load_fvecs(const std::string& path,
                                                    int max_n = -1) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    std::vector<std::vector<float>> vecs;
    int dim;
    while (f.read(reinterpret_cast<char*>(&dim), 4)) {
        if (max_n > 0 && (int)vecs.size() >= max_n) break;
        std::vector<float> v(dim);
        f.read(reinterpret_cast<char*>(v.data()), dim * sizeof(float));
        vecs.push_back(std::move(v));
    }
    return vecs;
}

static std::vector<std::vector<float>> load_fbin(const std::string& path,
                                                   int max_n = -1) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    int32_t n, d;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    size_t num = (max_n > 0 && max_n < n) ? (size_t)max_n : (size_t)n;
    std::vector<std::vector<float>> vecs(num);
    for (size_t i = 0; i < num; ++i) {
        vecs[i].resize(d);
        f.read(reinterpret_cast<char*>(vecs[i].data()), d * sizeof(float));
    }
    return vecs;
}

static std::vector<std::vector<float>> load_vectors(const std::string& path,
                                                      int max_n = -1) {
    if (path.size() >= 5 && path.substr(path.size()-5) == ".fbin")
        return load_fbin(path, max_n);
    return load_fvecs(path, max_n);
}

// Generate synthetic vectors
static void generate_synthetic(const std::vector<std::vector<float>>& base,
                                std::vector<std::vector<float>>& out,
                                size_t count, float sigma = 2.0f,
                                unsigned seed = 42) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> noise(0.0f, sigma);
    out.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const auto& src = base[i % base.size()];
        out[i].resize(src.size());
        for (size_t d = 0; d < src.size(); ++d)
            out[i][d] = src[d] + noise(gen);
    }
}

// ===================================================================
// Batch-delete dispatcher (same as update_benchmark.cpp)
// ===================================================================

static void do_batch_delete(VectorIndexAdapter* adapter,
                             const std::vector<size_t>& ids) {
    std::string name = adapter->get_algorithm_name();

    if (name == "HNSW") {
        auto* p = dynamic_cast<HNSWAdapter*>(adapter);
        if (p) { p->batch_delete(ids); return; }
    }
    if (name == "MN-RU") {
        auto* p = dynamic_cast<MNRUAdapter*>(adapter);
        if (p) { p->batch_delete(ids); return; }
    }
    if (name == "Wolverine") {
        auto* p = dynamic_cast<WolverineAdapter*>(adapter);
        if (p) { p->batch_delete(ids); return; }
    }
#ifdef BUILD_GREATOR
    if (name == "Greator") {
        auto* p = dynamic_cast<GreatorAdapter*>(adapter);
        if (p) { p->batch_delete(ids); return; }
    }
#endif
#ifdef BUILD_IPDISKANN
    if (name == "IP-DiskANN") {
        auto* p = dynamic_cast<IPDiskANNAdapter*>(adapter);
        if (p) { p->batch_delete(ids); return; }
    }
#endif
#ifdef BUILD_LMDISKANN
    if (name == "LM-DiskANN") {
        auto* p = dynamic_cast<LMDiskANNAdapter*>(adapter);
        if (p) { p->batch_delete(ids); return; }
    }
#endif
#ifdef BUILD_DISKANN
    if (name == "DiskANN") {
        auto* p = dynamic_cast<DiskANNAdapter*>(adapter);
        if (p) { p->batch_delete(ids); return; }
    }
#endif
#ifdef BUILD_CLEANN
    if (name == "CleANN" || name == "DiskANN") {
        auto* p = dynamic_cast<CleANNAdapter*>(adapter);
        if (p) { p->batch_delete(ids); return; }
    }
#endif
    for (size_t id : ids) adapter->delete_vector(id);
}

// ===================================================================
// Parameters
// ===================================================================

static std::unordered_map<std::string, std::string>
make_params(const std::string& algo_name, size_t max_elems, size_t threads,
            bool tight) {
    std::unordered_map<std::string, std::string> p;
    p["num_threads"]  = std::to_string(threads);
    p["threads"]      = std::to_string(threads);

    if (tight) {
        p["tight_alloc"] = "true";
    }

    if (algo_name == "Greator" || algo_name == "IP-DiskANN" ||
        algo_name == "LM-DiskANN") {
        p["max_points"] = std::to_string(max_elems);
        p["R"] = "64"; p["build_L"] = "200"; p["search_L"] = "100";
        p["alpha"] = "1.2";
        if (algo_name == "LM-DiskANN")
            p["merge_threshold"] = "10000";
    } else if (algo_name == "DiskANN" || algo_name == "DiskANN (CleANN-based)" ||
               algo_name == "CleANN") {
        p["max_points"] = std::to_string(max_elems);
        p["build_R"] = "64"; p["build_L"] = "200"; p["search_L"] = "100";
        p["alpha"] = "1.2";
        p["max_degree"] = "64"; p["L"] = "200";
    } else {
        // HNSW / MN-RU / Wolverine
        p["max_elements"] = std::to_string(max_elems);
        p["M"] = "16"; p["ef_construction"] = "200"; p["ef_search"] = "100";
    }
    return p;
}

// ===================================================================
// STATIC MODE: Build at several sizes, report RSS each time
// ===================================================================

static void run_static(const std::string& algorithm,
                        const std::string& base_path,
                        size_t max_total, size_t threads, bool tight) {
    std::cout << "\n========== STATIC MEMORY PROFILE ==========\n";
    std::cout << "Algorithm: " << algorithm << "  |  Tight: "
              << (tight ? "yes" : "no") << "\n\n";

    // Load all vectors we need
    auto all_vecs = load_vectors(base_path, (int)max_total);
    size_t dim = all_vecs[0].size();
    std::cout << "Loaded " << all_vecs.size() << " vectors (dim=" << dim << ")\n\n";

    double baseline_rss = vmrss_mb();
    std::cout << "Process baseline RSS: " << std::fixed << std::setprecision(1)
              << baseline_rss << " MB\n\n";

    // Test sizes
    std::vector<size_t> sizes = {10000, 20000, 30000, 40000, 50000};

    std::cout << std::setw(12) << "Vectors"
              << std::setw(12) << "MaxCap"
              << std::setw(12) << "RSS(MB)"
              << std::setw(14) << "IndexMem(MB)"
              << std::setw(14) << "Bytes/Vec"
              << std::setw(12) << "BuildTime"
              << "\n" << std::string(76, '-') << "\n";

    for (size_t sz : sizes) {
        if (sz > all_vecs.size()) break;

        // Determine max capacity
        size_t max_cap = tight ? (sz + 1000) : (sz * 2 + 10000);

        auto adapter = AdapterFactory::instance().create_adapter(algorithm);
        if (!adapter) throw std::runtime_error("Unknown algorithm: " + algorithm);

        auto params = make_params(adapter->get_algorithm_name(), max_cap, threads, tight);
        adapter->set_parameters(params);

        Dataset ds;
        for (size_t i = 0; i < sz; ++i)
            ds.add_vector(Vector(all_vecs[i]));

        auto t0 = std::chrono::high_resolution_clock::now();
        adapter->build_index(ds);
        auto t1 = std::chrono::high_resolution_clock::now();
        double build_sec = std::chrono::duration<double>(t1 - t0).count();

        double rss = vmrss_mb();
        double index_mem = rss - baseline_rss;
        double bytes_per_vec = (index_mem * 1024.0 * 1024.0) / sz;

        std::cout << std::setw(12) << sz
                  << std::setw(12) << max_cap
                  << std::setw(12) << std::fixed << std::setprecision(1) << rss
                  << std::setw(14) << std::setprecision(1) << index_mem
                  << std::setw(14) << std::setprecision(0) << bytes_per_vec
                  << std::setw(12) << std::setprecision(2) << build_sec
                  << "\n";

        // Destroy adapter to free memory before next build
        adapter.reset();

        // Give OS a chance to reclaim pages
        // (malloc may not immediately return memory to OS, but RSS usually
        //  drops significantly after large deallocations)
    }

    std::cout << "\n";
}

// ===================================================================
// DYNAMIC MODE: Build 25K, insert to 50K, delete to 25K
// ===================================================================

static void run_dynamic(const std::string& algorithm,
                         const std::string& base_path,
                         size_t max_total, size_t threads, bool tight) {
    size_t base_n = max_total / 2;      // 25K
    size_t insert_n = max_total - base_n; // 25K
    size_t batch_size = 5000;

    std::cout << "\n========== DYNAMIC MEMORY PROFILE ==========\n";
    std::cout << "Algorithm: " << algorithm << "  |  Tight: "
              << (tight ? "yes" : "no") << "\n";
    std::cout << "Build " << base_n << " → Insert to " << max_total
              << " → Delete to " << base_n << " (batches of " << batch_size << ")\n\n";

    // Load base vectors
    auto base_vecs = load_vectors(base_path, (int)base_n);
    size_t dim = base_vecs[0].size();

    // Generate synthetic insert vectors
    std::vector<std::vector<float>> synth_vecs;
    generate_synthetic(base_vecs, synth_vecs, insert_n, 2.0f, 42);

    double baseline_rss = vmrss_mb();
    std::cout << "Loaded " << base_vecs.size() << " base vectors (dim=" << dim
              << "), generated " << synth_vecs.size() << " synthetic vectors\n";
    std::cout << "Process baseline RSS: " << std::fixed << std::setprecision(1)
              << baseline_rss << " MB\n\n";

    // Create adapter — for tight mode, only allocate for exact capacity needed
    size_t max_cap = tight ? (max_total + 1000) : (max_total * 2 + 10000);

    auto adapter = AdapterFactory::instance().create_adapter(algorithm);
    if (!adapter) throw std::runtime_error("Unknown algorithm: " + algorithm);

    auto params = make_params(adapter->get_algorithm_name(), max_cap, threads, tight);
    adapter->set_parameters(params);

    // Build initial index
    Dataset ds;
    for (size_t i = 0; i < base_n; ++i)
        ds.add_vector(Vector(base_vecs[i]));

    auto t0 = std::chrono::high_resolution_clock::now();
    adapter->build_index(ds);
    auto t1 = std::chrono::high_resolution_clock::now();
    double build_sec = std::chrono::duration<double>(t1 - t0).count();

    double build_rss = vmrss_mb();
    double build_index_mem = build_rss - baseline_rss;

    std::cout << "Initial Build: " << base_n << " vectors, "
              << std::setprecision(2) << build_sec << "s, MaxCap=" << max_cap << "\n";
    std::cout << "  RSS=" << std::setprecision(1) << build_rss
              << " MB, IndexMem=" << build_index_mem << " MB\n\n";

    // Print table header
    std::cout << std::setw(10) << "Phase"
              << std::setw(10) << "Active"
              << std::setw(12) << "RSS(MB)"
              << std::setw(14) << "IndexMem(MB)"
              << std::setw(12) << "Delta(%)"
              << std::setw(14) << "Bytes/Vec"
              << "\n" << std::string(72, '-') << "\n";

    double ref_rss = build_rss;
    auto print_row = [&](const std::string& phase, size_t active) {
        double rss = vmrss_mb();
        double idx_mem = rss - baseline_rss;
        double delta_pct = (rss - ref_rss) / ref_rss * 100.0;
        double bpv = active > 0 ? (idx_mem * 1024.0 * 1024.0) / active : 0;
        std::cout << std::setw(10) << phase
                  << std::setw(10) << active
                  << std::setw(12) << std::setprecision(1) << rss
                  << std::setw(14) << std::setprecision(1) << idx_mem
                  << std::setw(12) << std::showpos << std::setprecision(1)
                  << delta_pct << std::noshowpos
                  << std::setw(14) << std::setprecision(0) << bpv
                  << "\n";
    };

    print_row("build", base_n);

    // ---- Insert phase ----
    size_t active = base_n;
    size_t inserted = 0;
    while (inserted < insert_n) {
        size_t batch = std::min(batch_size, insert_n - inserted);
        for (size_t i = 0; i < batch; ++i) {
            size_t id = base_n + inserted + i;
            adapter->insert_vector(Vector(synth_vecs[inserted + i]), id);
        }
        inserted += batch;
        active += batch;
        std::string label = "ins+" + std::to_string(inserted / 1000) + "K";
        print_row(label, active);
    }

    // ---- Delete phase ----
    // Delete the base vectors (IDs 0..base_n-1) in batches
    size_t deleted = 0;
    while (deleted < base_n) {
        size_t batch = std::min(batch_size, base_n - deleted);
        std::vector<size_t> del_ids;
        for (size_t i = 0; i < batch; ++i)
            del_ids.push_back(deleted + i);
        do_batch_delete(adapter.get(), del_ids);
        deleted += batch;
        active -= batch;
        std::string label = "del-" + std::to_string(deleted / 1000) + "K";
        print_row(label, active);
    }

    std::cout << "\n>>> Peak/Initial RSS ratio: "
              << std::setprecision(3) << vmrss_mb() / build_rss << "\n";
    std::cout << std::string(72, '=') << "\n";
}

// ===================================================================
// Main
// ===================================================================

int main(int argc, char* argv[]) {
    setvbuf(stdout, nullptr, _IOLBF, 0);

    std::string algorithm = "hnsw";
    std::string mode = "dynamic";
    std::string base_path = "datasets/sift/sift_base.fvecs";
    size_t max_total = 50000;
    size_t threads = 48;
    bool tight = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--algorithm" && i+1 < argc) algorithm = argv[++i];
        else if (a == "--mode" && i+1 < argc) mode = argv[++i];
        else if (a == "--base-path" && i+1 < argc) base_path = argv[++i];
        else if (a == "--max-total" && i+1 < argc) max_total = std::stoull(argv[++i]);
        else if (a == "--threads" && i+1 < argc) threads = std::stoull(argv[++i]);
        else if (a == "--tight") tight = true;
        else if (a == "--help") {
            std::cout << "Usage: memory_profile [options]\n"
                      << "  --algorithm <name>     Algorithm name\n"
                      << "  --mode <static|dynamic> Test mode (default: dynamic)\n"
                      << "  --max-total <n>        Max vectors (default: 50000)\n"
                      << "  --base-path <path>     Path to base vectors\n"
                      << "  --threads <n>          Threads (default: 48)\n"
                      << "  --tight                Use tight allocation (no over-provisioning)\n";
            return 0;
        }
    }

    // Normalize algorithm names
    std::string algo_lc = algorithm;
    std::transform(algo_lc.begin(), algo_lc.end(), algo_lc.begin(), ::tolower);
    if (algo_lc == "hnsw")                                       algorithm = "hnsw";
    else if (algo_lc == "mn-ru"  || algo_lc == "mnru")            algorithm = "mnru";
    else if (algo_lc == "wolverine")                              algorithm = "wolverine";
    else if (algo_lc == "greator")                                algorithm = "greator";
    else if (algo_lc == "ip-diskann" || algo_lc == "ipdiskann")   algorithm = "ipdiskann";
    else if (algo_lc == "lm-diskann" || algo_lc == "lmdiskann")   algorithm = "lmdiskann";
    else if (algo_lc == "diskann")                                algorithm = "diskann";
    else if (algo_lc == "cleann")                                 algorithm = "cleann";

    std::cout << "Memory Profile: " << algorithm
              << " | Mode: " << mode
              << " | Total: " << max_total
              << " | Tight: " << (tight ? "yes" : "no") << "\n";

    std::cout << "Available algorithms: ";
    for (auto& a : AdapterFactory::instance().get_available_algorithms())
        std::cout << a << " ";
    std::cout << "\n";

    try {
        if (mode == "static")
            run_static(algorithm, base_path, max_total, threads, tight);
        else
            run_dynamic(algorithm, base_path, max_total, threads, tight);
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
