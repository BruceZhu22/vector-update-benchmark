/**
 * update_benchmark.cpp  —  Pure-Insert & Pure-Delete Benchmark for Paper
 *
 * Metrics produced:
 *   1. Retrieval Efficiency  = QPS_after_update / QPS_from_scratch  (@fixed recall)
 *   2. Update Cost           = IPS (insert throughput) or DPS (delete throughput)
 *   3. Peak Memory Ratio     = peak_memory / initial_memory
 *
 * Test modes:
 *   insert  — build 1M, insert 1M more (5 epochs × 200K), end at 2M
 *   delete  — build 2M, delete 1M      (5 epochs × 200K), end at 1M
 *
 * Usage:
 *   ./update_benchmark --algorithm greator --mode insert --threads 48
 *   ./update_benchmark --algorithm hnsw    --mode delete --threads 48
 *
 * DiskANN variants share a namespace; compile separately with:
 *   cmake .. -DDISKANN_VARIANT=greator   && make update_benchmark
 *   cmake .. -DDISKANN_VARIANT=ipdiskann && make update_benchmark
 *   cmake .. -DDISKANN_VARIANT=lmdiskann && make update_benchmark
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include <algorithm>
#include <iomanip>
#include <set>
#include <unordered_set>
#include <memory>
#include <queue>
#include <cstring>
#include <cstdio>
#include <numeric>
#include <sys/stat.h>
#include <omp.h>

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
// Helpers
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

// Load FVECS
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

// Load FBIN (DiskANN format: header = int32 n, int32 d, then n*d floats)
// offset: skip this many vectors after the header (held-out inserts from same pool)
static std::vector<std::vector<float>> load_fbin(const std::string& path,
                                                   int max_n = -1,
                                                   size_t offset = 0) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    int32_t n, d;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (n < 0 || d <= 0) throw std::runtime_error("Bad fbin header in " + path);
    if (offset > (size_t)n)
        throw std::runtime_error("offset " + std::to_string(offset) +
                                 " exceeds n=" + std::to_string(n) + " in " + path);
    size_t available = (size_t)n - offset;
    size_t num = (max_n > 0 && (size_t)max_n < available) ? (size_t)max_n : available;
    if (offset > 0) {
        // 8-byte header + offset * d * sizeof(float)
        std::streamoff seek = 8 + static_cast<std::streamoff>(offset) *
                              static_cast<std::streamoff>(d) * sizeof(float);
        f.seekg(seek, std::ios::beg);
        if (!f) throw std::runtime_error("seek failed in " + path);
    }
    std::vector<std::vector<float>> vecs(num);
    for (size_t i = 0; i < num; ++i) {
        vecs[i].resize(d);
        f.read(reinterpret_cast<char*>(vecs[i].data()), d * sizeof(float));
        if (!f) throw std::runtime_error("short read in " + path + " at vector " +
                                         std::to_string(offset + i));
    }
    return vecs;
}

// Load FVECS with optional vector offset
static std::vector<std::vector<float>> load_fvecs_offset(const std::string& path,
                                                          int max_n = -1,
                                                          size_t offset = 0) {
    if (offset == 0) return load_fvecs(path, max_n);
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    // Peek dim from first record, then seek
    int32_t dim = 0;
    f.read(reinterpret_cast<char*>(&dim), 4);
    if (dim <= 0) throw std::runtime_error("Bad fvecs dim in " + path);
    std::streamoff rec = 4 + static_cast<std::streamoff>(dim) * sizeof(float);
    f.seekg(static_cast<std::streamoff>(offset) * rec, std::ios::beg);
    if (!f) throw std::runtime_error("seek failed in " + path);
    std::vector<std::vector<float>> vecs;
    while (f.read(reinterpret_cast<char*>(&dim), 4)) {
        if (max_n > 0 && (int)vecs.size() >= max_n) break;
        std::vector<float> v(dim);
        f.read(reinterpret_cast<char*>(v.data()), dim * sizeof(float));
        vecs.push_back(std::move(v));
    }
    return vecs;
}

// Auto-detect format by extension and load
static std::vector<std::vector<float>> load_vectors(const std::string& path,
                                                      int max_n = -1,
                                                      size_t offset = 0) {
    if (path.size() >= 5 && path.substr(path.size()-5) == ".fbin")
        return load_fbin(path, max_n, offset);
    return load_fvecs_offset(path, max_n, offset);
}

// Generate synthetic vectors: base + Gaussian noise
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
// Ground-truth computation (brute-force, OpenMP)
// ===================================================================

// Compute GT using original IDs from is_active bitset
static std::vector<std::vector<size_t>>
compute_gt(const std::vector<std::vector<float>>& all_vecs,
           const std::vector<bool>& is_active,
           const std::vector<std::vector<float>>& queries,
           size_t k, size_t num_threads) {

    size_t Q = queries.size();
    size_t N = all_vecs.size();
    size_t dim = queries[0].size();
    std::vector<std::vector<size_t>> gt(Q);

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 4)
    for (size_t q = 0; q < Q; ++q) {
        const float* qp = queries[q].data();
        std::priority_queue<std::pair<float, size_t>> heap;
        for (size_t i = 0; i < N; ++i) {
            if (!is_active[i]) continue;
            const float* vp = all_vecs[i].data();
            float dist = 0;
            for (size_t d = 0; d < dim; ++d) {
                float diff = qp[d] - vp[d];
                dist += diff * diff;
            }
            if (heap.size() < k)
                heap.push({dist, i});
            else if (dist < heap.top().first) {
                heap.pop();
                heap.push({dist, i});
            }
        }
        gt[q].resize(heap.size());
        size_t idx = heap.size();
        while (!heap.empty()) { gt[q][--idx] = heap.top().second; heap.pop(); }
    }
    return gt;
}

// Compute GT using sequential fresh IDs (for from-scratch comparison)
static std::vector<std::vector<size_t>>
compute_gt_fresh(const std::vector<std::vector<float>>& all_vecs,
                 const std::vector<size_t>& active_ids,   // maps fresh_id->orig_id
                 const std::vector<std::vector<float>>& queries,
                 size_t k, size_t num_threads) {

    size_t Q = queries.size();
    size_t N = active_ids.size();
    size_t dim = queries[0].size();
    std::vector<std::vector<size_t>> gt(Q);

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 4)
    for (size_t q = 0; q < Q; ++q) {
        const float* qp = queries[q].data();
        std::priority_queue<std::pair<float, size_t>> heap;
        for (size_t fi = 0; fi < N; ++fi) {
            const float* vp = all_vecs[active_ids[fi]].data();
            float dist = 0;
            for (size_t d = 0; d < dim; ++d) {
                float diff = qp[d] - vp[d];
                dist += diff * diff;
            }
            if (heap.size() < k)
                heap.push({dist, fi});      // fresh id
            else if (dist < heap.top().first) {
                heap.pop();
                heap.push({dist, fi});
            }
        }
        gt[q].resize(heap.size());
        size_t idx = heap.size();
        while (!heap.empty()) { gt[q][--idx] = heap.top().second; heap.pop(); }
    }
    return gt;
}

// ===================================================================
// Ground-truth cache: save/load to disk so GT is computed only once
// across all 8 algorithms (same data + same update pattern).
// ===================================================================

static void save_gt(const std::string& path,
                    const std::vector<std::vector<size_t>>& gt) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { std::cerr << "  [warn] cannot write GT cache: " << path << "\n"; return; }
    uint64_t Q = gt.size();
    uint64_t K = Q > 0 ? gt[0].size() : 0;
    f.write(reinterpret_cast<const char*>(&Q), 8);
    f.write(reinterpret_cast<const char*>(&K), 8);
    for (size_t q = 0; q < Q; ++q) {
        f.write(reinterpret_cast<const char*>(gt[q].data()), K * sizeof(size_t));
    }
}

static std::vector<std::vector<size_t>> load_gt(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open GT cache: " + path);
    uint64_t Q, K;
    f.read(reinterpret_cast<char*>(&Q), 8);
    f.read(reinterpret_cast<char*>(&K), 8);
    std::vector<std::vector<size_t>> gt(Q, std::vector<size_t>(K));
    for (size_t q = 0; q < Q; ++q) {
        f.read(reinterpret_cast<char*>(gt[q].data()), K * sizeof(size_t));
    }
    return gt;
}

static bool gt_file_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

static void ensure_dir(const std::string& dir) {
    if (!dir.empty()) {
        mkdir(dir.c_str(), 0755);
    }
}

// Get or compute GT, using cache file if available.
// label examples: "insert_initial", "insert_epoch1", "delete_epoch3", "mixed_epoch2"
static std::vector<std::vector<size_t>>
get_or_compute_gt(const std::vector<std::vector<float>>& all_vecs,
                  const std::vector<bool>& is_active,
                  const std::vector<std::vector<float>>& queries,
                  size_t k, size_t num_threads,
                  const std::string& gt_dir, const std::string& label) {
    if (!gt_dir.empty()) {
        std::string cache_path = gt_dir + "/gt_" + label + ".bin";
        if (gt_file_exists(cache_path)) {
            std::cout << "  Loading cached GT: " << cache_path << "... " << std::flush;
            auto gt = load_gt(cache_path);
            std::cout << "done (" << gt.size() << " queries)\n";
            return gt;
        }
        // Compute and save
        std::cout << "  Computing ground truth (" << label << ")... " << std::flush;
        auto gt = compute_gt(all_vecs, is_active, queries, k, num_threads);
        std::cout << "done → saving cache\n";
        ensure_dir(gt_dir);
        save_gt(cache_path, gt);
        return gt;
    }
    // No cache dir, just compute
    std::cout << "  Computing ground truth... " << std::flush;
    auto gt = compute_gt(all_vecs, is_active, queries, k, num_threads);
    std::cout << "done\n";
    return gt;
}

// Same for fresh GT (from-scratch comparison uses sequential IDs)
static std::vector<std::vector<size_t>>
get_or_compute_gt_fresh(const std::vector<std::vector<float>>& all_vecs,
                        const std::vector<size_t>& active_ids,
                        const std::vector<std::vector<float>>& queries,
                        size_t k, size_t num_threads,
                        const std::string& gt_dir, const std::string& label) {
    if (!gt_dir.empty()) {
        std::string cache_path = gt_dir + "/gt_" + label + ".bin";
        if (gt_file_exists(cache_path)) {
            std::cout << "  Loading cached fresh GT: " << cache_path << "... " << std::flush;
            auto gt = load_gt(cache_path);
            std::cout << "done (" << gt.size() << " queries)\n";
            return gt;
        }
        std::cout << "  Computing fresh ground truth (" << label << ")... " << std::flush;
        auto gt = compute_gt_fresh(all_vecs, active_ids, queries, k, num_threads);
        std::cout << "done → saving cache\n";
        ensure_dir(gt_dir);
        save_gt(cache_path, gt);
        return gt;
    }
    std::cout << "  Computing fresh ground truth... " << std::flush;
    auto gt = compute_gt_fresh(all_vecs, active_ids, queries, k, num_threads);
    std::cout << "done\n";
    return gt;
}

// ===================================================================
// Recall / QPS measurement  (multi-threaded)
// Pre-constructs Vector objects & GT sets outside the timed region
// to measure pure search throughput.
// ===================================================================

struct RecallQPS { double recall; double qps; };

static RecallQPS measure_recall_qps(
        VectorIndexAdapter* adapter,
        const std::vector<std::vector<float>>& queries,
        const std::vector<std::vector<size_t>>& gt,
        size_t k, int ef_search, size_t num_threads) {

    adapter->set_ef_search(ef_search);
    size_t Q = std::min(queries.size(), gt.size());

    // --- Pre-construct Vector objects BEFORE timing ---
    std::vector<Vector> query_vecs;
    query_vecs.reserve(Q);
    for (size_t i = 0; i < Q; ++i)
        query_vecs.emplace_back(queries[i]);

    // --- Pre-construct GT hash sets BEFORE timing ---
    std::vector<std::unordered_set<size_t>> gt_sets(Q);
    std::vector<size_t> gt_k(Q);
    for (size_t i = 0; i < Q; ++i) {
        size_t gk = std::min(k, gt[i].size());
        gt_k[i] = gk;
        gt_sets[i].reserve(gk * 2);
        for (size_t j = 0; j < gk; ++j)
            gt_sets[i].insert(gt[i][j]);
    }

    std::vector<double> rq(Q, 0.0);
    std::vector<int> valid(Q, 0);

    // --- Only time the search + recall computation ---
    auto t0 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 8)
    for (size_t i = 0; i < Q; ++i) {
        try {
            auto res = adapter->search(query_vecs[i], k);
            if (res.neighbors.empty()) continue;
            int hits = 0;
            for (size_t j = 0; j < res.neighbors.size() && j < k; ++j)
                if (gt_sets[i].count(res.neighbors[j])) ++hits;
            rq[i] = double(hits) / gt_k[i];
            valid[i] = 1;
        } catch (...) {}
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    double sum_r = 0; int cnt = 0;
    for (size_t i = 0; i < Q; ++i) if (valid[i]) { sum_r += rq[i]; ++cnt; }
    double recall = cnt > 0 ? sum_r / cnt : 0;
    double qps    = cnt > 0 ? cnt * 1000.0 / ms : 0;
    return {recall, qps};
}

// Binary search for ef_search achieving target recall.
// Returns {ef, recall, qps}.
struct TuneResult { int ef; double recall; double qps; };

static TuneResult tune_ef(VectorIndexAdapter* adapter,
                           const std::vector<std::vector<float>>& queries,
                           const std::vector<std::vector<size_t>>& gt,
                           size_t k, double target, size_t threads) {

    // First check max ef
    auto mx = measure_recall_qps(adapter, queries, gt, k, 500, threads);
    if (mx.recall < target) {
        std::cout << "    [warn] max recall=" << std::fixed << std::setprecision(3)
                  << mx.recall << " < target " << target << "\n";
        return {500, mx.recall, mx.qps};
    }

    int lo = (int)k, hi = 500, best = hi;
    double br = mx.recall, bq = mx.qps;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        auto r = measure_recall_qps(adapter, queries, gt, k, mid, threads);
        if (r.recall >= target) { hi = mid; best = mid; br = r.recall; bq = r.qps; }
        else lo = mid + 1;
    }
    // Final precise measurement at best ef
    auto fin = measure_recall_qps(adapter, queries, gt, k, best, threads);
    return {best, fin.recall, fin.qps};
}

// ===================================================================
// Batch-delete dispatcher  (dynamic_cast to concrete type)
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
    // Fallback
    for (size_t id : ids) adapter->delete_vector(id);
}

// Prepare adapter shell so load_index() can succeed (DiskANN-family needs
// initialize_index; HNSW/MN-RU need a 1-point build before load overwrites).
static void prepare_adapter_for_load(VectorIndexAdapter* adapter,
                                     const std::string& algorithm,
                                     size_t dim,
                                     const std::vector<float>& sample_vec) {
#ifdef BUILD_GREATOR
    if (auto* g = dynamic_cast<GreatorAdapter*>(adapter)) { g->prepare_load(dim); return; }
#endif
#ifdef BUILD_IPDISKANN
    if (auto* g = dynamic_cast<IPDiskANNAdapter*>(adapter)) { g->prepare_load(dim); return; }
#endif
#ifdef BUILD_LMDISKANN
    if (auto* g = dynamic_cast<LMDiskANNAdapter*>(adapter)) { g->prepare_load(dim); return; }
#endif
#ifdef BUILD_DISKANN
    if (auto* g = dynamic_cast<DiskANNAdapter*>(adapter)) { g->prepare_load(dim); return; }
#endif
    if (algorithm == "hnsw" || algorithm == "mnru") {
        Dataset shell;
        shell.add_vector(Vector(sample_vec));
        adapter->build_index(shell);
    }
}

// Parallel insert range [start_id, end_id). Official DiskANN/hnswlib tools use
// OpenMP over insert_point/addPoint; our harness previously inserted serially.
// Mark is_active after the parallel region (vector<bool> is not concurrent-safe).
static void parallel_insert_range(
        VectorIndexAdapter* adapter,
        const std::vector<std::vector<float>>& all_vecs,
        std::vector<bool>& is_active,
        size_t start_id, size_t end_id, size_t num_threads) {
    if (end_id <= start_id) return;
    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 64)
    for (size_t id = start_id; id < end_id; ++id) {
        adapter->insert_vector(Vector(all_vecs[id]), id);
    }
    for (size_t id = start_id; id < end_id; ++id) {
        is_active[id] = true;
    }
}

// ===================================================================
// Set algorithm-specific parameters
// ===================================================================

static std::unordered_map<std::string, std::string>
make_params(const std::string& algo_name, size_t max_elems, size_t threads) {
    std::unordered_map<std::string, std::string> p;
    p["num_threads"]  = std::to_string(threads);
    p["threads"]      = std::to_string(threads);

    if (algo_name == "Greator") {
        p["max_points"] = std::to_string(max_elems);
        p["R"] = "64"; p["build_L"] = "200"; p["search_L"] = "100"; p["alpha"] = "1.2";
    } else if (algo_name == "IP-DiskANN") {
        p["max_points"] = std::to_string(max_elems);
        p["R"] = "64"; p["build_L"] = "200"; p["search_L"] = "100"; p["alpha"] = "1.2";
    } else if (algo_name == "LM-DiskANN") {
        p["max_points"] = std::to_string(max_elems);
        p["R"] = "64"; p["build_L"] = "200"; p["search_L"] = "100"; p["alpha"] = "1.2";
        // Scale merge threshold ~10% of capacity/2 (≈10% of base for 2x growth)
        p["merge_threshold"] = std::to_string(std::max<size_t>(100000, max_elems / 20));
    } else if (algo_name == "DiskANN") {
        // Original DiskANN (tag-based)
        p["max_points"] = std::to_string(max_elems);
        p["build_R"] = "64"; p["build_L"] = "200"; p["search_L"] = "100"; p["alpha"] = "1.2";
    } else if (algo_name == "CleANN" || algo_name == "DiskANN (CleANN-based)") {
        // CleANN (bridge-based DiskANN variant) — keep build_L vs search_L separate
        p["max_points"] = std::to_string(max_elems);
        p["max_degree"] = "64"; p["build_L"] = "200"; p["search_L"] = "100"; p["alpha"] = "1.2";
    } else {
        // HNSW / MN-RU / Wolverine
        // M=32 → layer-0 max degree 2M=64, fair vs DiskANN R=64
        p["max_elements"] = std::to_string(max_elems);
        p["M"] = "32"; p["ef_construction"] = "200"; p["ef_search"] = "100";
    }
    return p;
}

// ===================================================================
// Build a fresh index from active vectors  (for from-scratch QPS)
// ===================================================================

static TuneResult measure_from_scratch(
        const std::string& algorithm,
        const std::vector<std::vector<float>>& all_vecs,
        const std::vector<bool>& is_active,
        const std::vector<std::vector<float>>& queries,
        size_t k, double target_recall, size_t threads,
        double& build_secs,
        const std::string& gt_dir = "",
        const std::string& gt_label = "scratch") {

    // Collect active vectors and build mapping
    std::vector<size_t> active_ids;
    for (size_t i = 0; i < all_vecs.size(); ++i)
        if (is_active[i]) active_ids.push_back(i);

    std::cout << "  Building from scratch with " << active_ids.size() << " vectors... " << std::flush;

    auto adapter = AdapterFactory::instance().create_adapter(algorithm);
    if (!adapter) throw std::runtime_error("Cannot create adapter " + algorithm);

    // Greator's old library builds better graphs with tight capacity;
    // DiskANN-v2 based adapters need 1.5x headroom at multi-million scale.
    size_t scratch_cap;
    std::string algo_name = adapter->get_algorithm_name();
    if (algo_name == "Greator") {
        scratch_cap = active_ids.size() + 10000;
    } else {
        scratch_cap = std::max(active_ids.size() + 10000,
                               (size_t)(active_ids.size() * 1.5));
    }
    auto params = make_params(adapter->get_algorithm_name(),
                               scratch_cap, threads);
    adapter->set_parameters(params);

    Dataset ds;
    for (size_t fi = 0; fi < active_ids.size(); ++fi)
        ds.add_vector(Vector(all_vecs[active_ids[fi]]));

    auto t0 = std::chrono::high_resolution_clock::now();
    adapter->build_index(ds);
    auto t1 = std::chrono::high_resolution_clock::now();
    build_secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << std::fixed << std::setprecision(2) << build_secs << "s\n";

    // Compute fresh ground truth (with fresh sequential IDs)
    auto gt = get_or_compute_gt_fresh(all_vecs, active_ids, queries, k, threads,
                                       gt_dir, gt_label);

    std::cout << "  Tuning ef_search (from-scratch)...\n";
    auto res = tune_ef(adapter.get(), queries, gt, k, target_recall, threads);
    return res;
}

// ===================================================================
// Epoch result
// ===================================================================

struct EpochResult {
    int    epoch;
    size_t num_ops;
    double wall_sec;
    double throughput;    // IPS or DPS
    int    ef;
    double recall;
    double qps;
    double mem_mb;        // VmRSS after epoch
    size_t index_size;    // number of active vectors

    // QPS at secondary recall target
    int    ef2;
    double recall2;
    double qps2;

    // Degree stats (MaxD / AvgD / MinD / count deg<2)
    size_t max_deg = 0;
    double avg_deg = 0.0;
    size_t min_deg = 0;
    size_t deg_lt2 = 0;
};

// ===================================================================
// INSERT-ONLY TEST:  build 1M  →  insert to 2M
// ===================================================================

static void run_insert_test(const std::string& algorithm,
                             size_t base_n, size_t total_insert, size_t epochs,
                             size_t num_queries, size_t k,
                             double target95, double target90,
                             size_t threads,
                             const std::string& gt_dir = "",
                             const std::string& base_path = "datasets/sift/sift_base.fvecs",
                             const std::string& query_path = "datasets/sift/sift_query.fvecs",
                             const std::string& update_path = "",
                             size_t update_offset = 0,
                             const std::string& save_index_path = "",
                             const std::string& load_index_path = "",
                             bool skip_scratch = false) {

    // Pre-format target recall labels to avoid sticky setprecision issues
    char t95b[16], t90b[16];
    std::snprintf(t95b, sizeof(t95b), "%.2f", target95);
    std::snprintf(t90b, sizeof(t90b), "%.2f", target90);
    std::string t95(t95b), t90(t90b);

    std::cout << "\n" << std::string(80, '=')
              << "\nINSERT-ONLY TEST  (" << base_n/1000 << "K -> "
              << (base_n + total_insert)/1000 << "K)\n"
              << "Algorithm: " << algorithm << "  |  Threads: " << threads
              << "  |  Epochs: " << epochs << "\n"
              << std::string(80, '=') << "\n";

    // Load data
    std::cout << "[1/6] Loading base vectors from " << base_path << "...\n";
    auto base_vecs = load_vectors(base_path, (int)base_n);
    auto query_vecs = load_vectors(query_path, (int)num_queries);
    size_t dim = base_vecs[0].size();
    std::cout << "  Loaded " << base_vecs.size() << " base, "
              << query_vecs.size() << " queries (dim=" << dim << ")\n";

    // Generate or load update vectors (held-out / OOD)
    std::vector<std::vector<float>> synth_vecs;
    if (!update_path.empty()) {
        std::cout << "[2/6] Loading " << total_insert << " update vectors from "
                  << update_path;
        if (update_offset > 0)
            std::cout << " (offset=" << update_offset << ", held-out IID)";
        else
            std::cout << " (OOD/external)";
        std::cout << "...\n";
        auto upd_vecs = load_vectors(update_path, (int)total_insert, update_offset);
        if (upd_vecs.size() < total_insert) {
            throw std::runtime_error(
                "update file has only " + std::to_string(upd_vecs.size()) +
                " vectors after offset " + std::to_string(update_offset) +
                ", need " + std::to_string(total_insert));
        }
        synth_vecs = std::move(upd_vecs);
        std::cout << "  Loaded " << synth_vecs.size() << " update vectors (no wrap)\n";
    } else {
        std::cout << "[2/6] Generating " << total_insert << " synthetic vectors...\n";
        generate_synthetic(base_vecs, synth_vecs, total_insert, 2.0f, 42);
    }

    // Concatenate all vectors: [0..base_n-1] = base, [base_n..base_n+total_insert-1] = synth
    size_t total_cap = base_n + total_insert;
    std::vector<std::vector<float>> all_vecs(total_cap);
    for (size_t i = 0; i < base_n; ++i) all_vecs[i] = base_vecs[i];
    for (size_t i = 0; i < total_insert; ++i) all_vecs[base_n + i] = synth_vecs[i];

    std::vector<bool> is_active(total_cap, false);
    for (size_t i = 0; i < base_n; ++i) is_active[i] = true;

    // Create adapter & build or load initial index
    auto adapter = AdapterFactory::instance().create_adapter(algorithm);
    if (!adapter) throw std::runtime_error("Unknown algorithm: " + algorithm);

    auto params = make_params(adapter->get_algorithm_name(), total_cap + 10000, threads);
    adapter->set_parameters(params);

    double build_sec = 0;
    if (!load_index_path.empty()) {
        std::cout << "[3/6] Loading initial index from " << load_index_path << "...\n";
        auto t0 = std::chrono::high_resolution_clock::now();
        prepare_adapter_for_load(adapter.get(), algorithm, dim, base_vecs[0]);
        adapter->load_index(load_index_path);
        auto t1 = std::chrono::high_resolution_clock::now();
        build_sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "  Load time: " << std::fixed << std::setprecision(2) << build_sec << "s"
                  << "  Memory: " << std::setprecision(1) << vmrss_mb() << " MB\n";
    } else {
        std::cout << "[3/6] Building initial index (" << base_n << " vectors)...\n";
        Dataset init_ds;
        for (size_t i = 0; i < base_n; ++i)
            init_ds.add_vector(Vector(base_vecs[i]));

        auto t0 = std::chrono::high_resolution_clock::now();
        adapter->build_index(init_ds);
        auto t1 = std::chrono::high_resolution_clock::now();
        build_sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "  Build time: " << std::fixed << std::setprecision(2) << build_sec << "s"
                  << "  Memory: " << std::setprecision(1) << vmrss_mb() << " MB\n";

        if (!save_index_path.empty()) {
            std::cout << "  Saving index to " << save_index_path << "...\n";
            try {
                auto slash = save_index_path.find_last_of('/');
                if (slash != std::string::npos)
                    ensure_dir(save_index_path.substr(0, slash));
                adapter->save_index(save_index_path);
            } catch (const std::exception& e) {
                std::cerr << "  WARNING: save_index failed (continuing in-process): "
                          << e.what() << "\n";
            }
        }
    }
    double init_mem = vmrss_mb();

    // Initial GT + QPS
    std::cout << "[4/6] Initial quality evaluation...\n";
    auto gt0 = get_or_compute_gt(all_vecs, is_active, query_vecs, k, threads,
                                  gt_dir, "insert_initial");

    auto res95 = tune_ef(adapter.get(), query_vecs, gt0, k, target95, threads);
    auto res90 = tune_ef(adapter.get(), query_vecs, gt0, k, target90, threads);

    std::cout << "  @" << t95 << " recall: ef=" << res95.ef
              << " recall=" << std::setprecision(3) << res95.recall
              << " QPS=" << std::setprecision(0) << res95.qps << "\n";
    std::cout << "  @" << t90 << " recall: ef=" << res90.ef
              << " recall=" << std::setprecision(3) << res90.recall
              << " QPS=" << std::setprecision(0) << res90.qps << "\n";

    {
        auto ds = adapter->get_degree_stats();
        ds.print();
    }

    double init_qps95 = res95.qps;
    double peak_mem = init_mem;

    // ---- Epochs ----
    std::cout << "\n[5/6] Running " << epochs << " insert epochs...\n";
    size_t ops_per_epoch = total_insert / epochs;
    std::vector<EpochResult> epoch_results;

    for (size_t ep = 0; ep < epochs; ++ep) {
        size_t start_id = base_n + ep * ops_per_epoch;
        size_t end_id   = (ep + 1 == epochs) ? base_n + total_insert
                                              : base_n + (ep + 1) * ops_per_epoch;
        size_t n_ops = end_id - start_id;

        std::cout << "\n--- Epoch " << (ep+1) << "/" << epochs
                  << ": insert " << n_ops << " vectors (ID " << start_id
                  << ".." << (end_id-1) << ") ---\n";

        auto ep_t0 = std::chrono::high_resolution_clock::now();
        parallel_insert_range(adapter.get(), all_vecs, is_active,
                              start_id, end_id, threads);
        auto ep_t1 = std::chrono::high_resolution_clock::now();
        double ep_sec = std::chrono::duration<double>(ep_t1 - ep_t0).count();
        double ips = n_ops / ep_sec;

        double mem_now = vmrss_mb();
        if (mem_now > peak_mem) peak_mem = mem_now;

        // Count active
        size_t n_active = 0;
        for (size_t i = 0; i < total_cap; ++i) if (is_active[i]) ++n_active;

        auto ds = adapter->get_degree_stats();

        std::cout << "  Insert: " << std::fixed << std::setprecision(2)
                  << ep_sec << "s  IPS=" << std::setprecision(0) << ips
                  << "  active=" << n_active << "  mem=" << std::setprecision(1) << mem_now << "MB\n";
        ds.print();

        // GT + QPS evaluation
        auto gt = get_or_compute_gt(all_vecs, is_active, query_vecs, k, threads,
                                     gt_dir, "insert_epoch" + std::to_string(ep+1));

        auto r95 = tune_ef(adapter.get(), query_vecs, gt, k, target95, threads);
        auto r90 = tune_ef(adapter.get(), query_vecs, gt, k, target90, threads);

        std::cout << "  @" << t95 << ": ef=" << r95.ef << " recall="
                  << std::setprecision(3) << r95.recall << " QPS="
                  << std::setprecision(0) << r95.qps << "\n";
        std::cout << "  @" << t90 << ": ef=" << r90.ef << " recall="
                  << std::setprecision(3) << r90.recall << " QPS="
                  << std::setprecision(0) << r90.qps << "\n";

        epoch_results.push_back({(int)(ep+1), n_ops, ep_sec, ips,
                                  r95.ef, r95.recall, r95.qps, mem_now, n_active,
                                  r90.ef, r90.recall, r90.qps,
                                  ds.max_degree, ds.avg_degree, ds.min_degree,
                                  ds.count_low_degree});
    }

    // ---- From-scratch comparison ----
    double final_qps95 = epoch_results.back().qps;
    double final_qps90 = epoch_results.back().qps2;
    double scratch_build_sec = 0;
    TuneResult scratch95{0, 0, 0};

    if (skip_scratch) {
        std::cout << "\n[6/6] From-scratch comparison SKIPPED (--skip-scratch)\n";
        adapter.reset();
    } else {
        std::cout << "\n[6/6] From-scratch comparison...\n";
        // Destroy existing adapter to free memory
        adapter.reset();

        scratch95 = measure_from_scratch(algorithm, all_vecs, is_active,
                                           query_vecs, k, target95, threads, scratch_build_sec,
                                           gt_dir, "insert_scratch");
    }
    // ---- Print summary ----
    std::cout << "\n" << std::string(80, '=')
              << "\nRESULTS SUMMARY — INSERT-ONLY — " << algorithm
              << "\n" << std::string(80, '=') << "\n";

    std::cout << "\nInitial Build: " << base_n << " vectors, "
              << std::fixed << std::setprecision(2) << build_sec << "s, "
              << "QPS@" << t95 << "=" << std::setprecision(0) << init_qps95
              << ", mem=" << std::setprecision(1) << init_mem << "MB\n";

    std::cout << "\nEpoch | Vectors  | Inserts |  Time(s) |     IPS  | QPS@"
              << t95 << " | ef  | Recall | QPS@" << t90
              << " | ef  | Recall | Mem(MB) | MaxD | AvgD | MinD | D<2\n";
    std::cout << std::string(150, '-') << "\n";
    for (auto& e : epoch_results) {
        std::cout << std::setw(5) << e.epoch << " | "
                  << std::setw(8) << e.index_size << " | "
                  << std::setw(7) << e.num_ops << " | "
                  << std::setw(8) << std::fixed << std::setprecision(2) << e.wall_sec << " | "
                  << std::setw(8) << std::setprecision(0) << e.throughput << " | "
                  << std::setw(8) << e.qps << " | "
                  << std::setw(3) << e.ef << " | "
                  << std::setw(5) << std::setprecision(3) << e.recall << "  | "
                  << std::setw(8) << std::setprecision(0) << e.qps2 << " | "
                  << std::setw(3) << e.ef2 << " | "
                  << std::setw(5) << std::setprecision(3) << e.recall2 << "  | "
                  << std::setw(7) << std::setprecision(1) << e.mem_mb << " | "
                  << std::setw(4) << e.max_deg << " | "
                  << std::setw(5) << std::setprecision(2) << e.avg_deg << " | "
                  << std::setw(4) << e.min_deg << " | "
                  << e.deg_lt2 << "\n";
    }

    if (!skip_scratch) {
        std::cout << "\nFrom-scratch build: " << std::setprecision(2) << scratch_build_sec << "s"
                  << "  QPS@" << t95 << "=" << std::setprecision(0) << scratch95.qps
                  << " (ef=" << scratch95.ef << " recall=" << std::setprecision(3) << scratch95.recall << ")\n";
    }

    std::cout << "\n>>> KEY METRICS <<<\n";
    double ratio95 = scratch95.qps > 0 ? final_qps95 / scratch95.qps : 0;
    double mem_ratio = init_mem > 0 ? peak_mem / init_mem : 0;
    double avg_ips = 0;
    for (auto& e : epoch_results) avg_ips += e.throughput;
    avg_ips /= epoch_results.size();

    if (!skip_scratch) {
        std::cout << "  Retrieval Efficiency @" << t95 << " = "
                  << std::setprecision(3) << ratio95
                  << "  (" << std::setprecision(0) << final_qps95
                  << " / " << scratch95.qps << ")\n";
    } else {
        std::cout << "  Final QPS@" << t95 << " = " << std::setprecision(0) << final_qps95
                  << "  (RE skipped — no from-scratch)\n";
    }
    std::cout << "  Avg Insert Throughput (IPS) = " << std::setprecision(0) << avg_ips << "\n";
    std::cout << "  Peak Memory = " << std::setprecision(1) << peak_mem << " MB"
              << "  |  Initial = " << init_mem << " MB"
              << "  |  Ratio = " << std::setprecision(3) << mem_ratio << "\n";

    std::cout << std::string(80, '=') << "\n";
}

// ===================================================================
// DELETE-ONLY TEST:  batch-build total_n  →  delete synth_n down to base_n
// Optional --load-index: load an index that ALREADY contains all total_n
// points (e.g. saved 10M base), then delete IDs [base_n, total_n).
// Does NOT insert/grow — load must be a pure batch-built full index.
// ===================================================================

static void run_delete_test(const std::string& algorithm,
                             size_t base_n, size_t synth_n, size_t epochs,
                             size_t num_queries, size_t k,
                             double target95, double target90,
                             size_t threads,
                             const std::string& gt_dir = "",
                             const std::string& base_path = "datasets/sift/sift_base.fvecs",
                             const std::string& query_path = "datasets/sift/sift_query.fvecs",
                             const std::string& update_path = "",
                             size_t update_offset = 0,
                             const std::string& load_index_path = "",
                             bool skip_scratch = false) {

    // Pre-format target recall labels to avoid sticky setprecision issues
    char t95b[16], t90b[16];
    std::snprintf(t95b, sizeof(t95b), "%.2f", target95);
    std::snprintf(t90b, sizeof(t90b), "%.2f", target90);
    std::string t95(t95b), t90(t90b);

    size_t total_n = base_n + synth_n;

    std::cout << "\n" << std::string(80, '=')
              << "\nDELETE-ONLY TEST  (" << total_n/1000 << "K -> "
              << base_n/1000 << "K)\n"
              << "Algorithm: " << algorithm << "  |  Threads: " << threads
              << "  |  Epochs: " << epochs << "\n";
    if (!load_index_path.empty())
        std::cout << "Load full " << total_n/1000 << "K index, then delete ["
                  << base_n << "," << total_n << ")\n";
    std::cout << std::string(80, '=') << "\n";

    // For delete, "base" vectors that remain are [0, base_n) and deleted are
    // [base_n, total_n). Load contiguous [0, total_n) from base_path when
    // update_path empty or offset==base_n (held-out second half of same file).
    std::cout << "[1/6] Loading vectors [0," << total_n << ") from " << base_path << "...\n";
    auto all_loaded = load_vectors(base_path, (int)total_n, 0);
    if (all_loaded.size() < total_n)
        throw std::runtime_error("base file too small for delete total_n");
    auto query_vecs = load_vectors(query_path, (int)num_queries);
    size_t dim = all_loaded[0].size();
    std::cout << "  Loaded " << all_loaded.size() << " vectors, "
              << query_vecs.size() << " queries (dim=" << dim << ")\n";

    std::vector<std::vector<float>> all_vecs = std::move(all_loaded);
    std::vector<bool> is_active(total_n, true);

    auto adapter = AdapterFactory::instance().create_adapter(algorithm);
    if (!adapter) throw std::runtime_error("Unknown algorithm: " + algorithm);

    auto params = make_params(adapter->get_algorithm_name(), total_n + 10000, threads);
    adapter->set_parameters(params);

    double build_sec = 0;
    if (!load_index_path.empty()) {
        std::cout << "[3/6] Loading full index (" << total_n << ") from "
                  << load_index_path << "...\n";
        auto t0 = std::chrono::high_resolution_clock::now();
        prepare_adapter_for_load(adapter.get(), algorithm, dim, all_vecs[0]);
        adapter->load_index(load_index_path);
        auto t1 = std::chrono::high_resolution_clock::now();
        build_sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "  Load time: " << std::fixed << std::setprecision(2)
                  << build_sec << "s  mem=" << std::setprecision(1)
                  << vmrss_mb() << " MB\n";
    } else {
        std::cout << "[3/6] Building initial index (" << total_n << " vectors)...\n";
        Dataset init_ds;
        for (size_t i = 0; i < total_n; ++i)
            init_ds.add_vector(Vector(all_vecs[i]));
        auto t0 = std::chrono::high_resolution_clock::now();
        adapter->build_index(init_ds);
        auto t1 = std::chrono::high_resolution_clock::now();
        build_sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "  Build time: " << std::fixed << std::setprecision(2) << build_sec << "s"
                  << "  Memory: " << std::setprecision(1) << vmrss_mb() << " MB\n";
    }
    double init_mem = vmrss_mb();
    (void)update_path;
    (void)update_offset;

    // Initial GT + QPS
    std::cout << "[4/6] Initial quality evaluation...\n";
    auto gt0 = get_or_compute_gt(all_vecs, is_active, query_vecs, k, threads,
                                  gt_dir, "delete_initial");

    auto res95 = tune_ef(adapter.get(), query_vecs, gt0, k, target95, threads);
    auto res90 = tune_ef(adapter.get(), query_vecs, gt0, k, target90, threads);

    std::cout << "  @" << t95 << " recall: ef=" << res95.ef
              << " recall=" << std::setprecision(3) << res95.recall
              << " QPS=" << std::setprecision(0) << res95.qps << "\n";
    std::cout << "  @" << t90 << " recall: ef=" << res90.ef
              << " recall=" << std::setprecision(3) << res90.recall
              << " QPS=" << std::setprecision(0) << res90.qps << "\n";

    double init_qps95 = res95.qps;
    double peak_mem = init_mem;

    // ---- Epochs: delete synthetic vectors ----
    std::cout << "\n[5/6] Running " << epochs << " delete epochs...\n";
    size_t ops_per_epoch = synth_n / epochs;
    std::vector<EpochResult> epoch_results;

    for (size_t ep = 0; ep < epochs; ++ep) {
        size_t start_id = base_n + ep * ops_per_epoch;
        size_t end_id   = (ep + 1 == epochs) ? total_n
                                              : base_n + (ep + 1) * ops_per_epoch;
        size_t n_ops = end_id - start_id;

        std::cout << "\n--- Epoch " << (ep+1) << "/" << epochs
                  << ": delete " << n_ops << " vectors (ID " << start_id
                  << ".." << (end_id-1) << ") ---\n";

        // Collect IDs
        std::vector<size_t> ids;
        ids.reserve(n_ops);
        for (size_t id = start_id; id < end_id; ++id) ids.push_back(id);

        auto ep_t0 = std::chrono::high_resolution_clock::now();
        try {
            do_batch_delete(adapter.get(), ids);
        } catch (const std::exception& e) {
            std::cerr << "exception during batch_delete (type="
                      << typeid(e).name() << "): " << e.what() << std::endl;
            // Fall back to one-by-one to locate the failing id (also covers system_error)
            for (size_t i = 0; i < ids.size(); ++i) {
                try {
                    adapter->delete_vector(ids[i]);
                } catch (const std::exception& e2) {
                    std::cerr << "  Failed on id=" << ids[i] << " (i=" << i
                              << "): " << e2.what() << std::endl;
                    throw;
                }
            }
        }
        auto ep_t1 = std::chrono::high_resolution_clock::now();
        double ep_sec = std::chrono::duration<double>(ep_t1 - ep_t0).count();
        double dps = n_ops / ep_sec;

        // Update tracking
        for (size_t id = start_id; id < end_id; ++id) is_active[id] = false;

        double mem_now = vmrss_mb();
        if (mem_now > peak_mem) peak_mem = mem_now;

        size_t n_active = 0;
        for (size_t i = 0; i < total_n; ++i) if (is_active[i]) ++n_active;

        std::cout << "  Delete: " << std::fixed << std::setprecision(2)
                  << ep_sec << "s  DPS=" << std::setprecision(0) << dps
                  << "  active=" << n_active << "  mem=" << std::setprecision(1) << mem_now << "MB\n";

        // GT + QPS evaluation
        auto gt = get_or_compute_gt(all_vecs, is_active, query_vecs, k, threads,
                                     gt_dir, "delete_epoch" + std::to_string(ep+1));

        auto r95 = tune_ef(adapter.get(), query_vecs, gt, k, target95, threads);
        auto r90 = tune_ef(adapter.get(), query_vecs, gt, k, target90, threads);

        std::cout << "  @" << target95 << ": ef=" << r95.ef << " recall="
                  << std::setprecision(3) << r95.recall << " QPS="
                  << std::setprecision(0) << r95.qps << "\n";
        std::cout << "  @" << target90 << ": ef=" << r90.ef << " recall="
                  << std::setprecision(3) << r90.recall << " QPS="
                  << std::setprecision(0) << r90.qps << "\n";

        epoch_results.push_back({(int)(ep+1), n_ops, ep_sec, dps,
                                  r95.ef, r95.recall, r95.qps, mem_now, n_active,
                                  r90.ef, r90.recall, r90.qps});
    }

    // ---- From-scratch comparison ----
    double final_qps95 = epoch_results.back().qps;
    double final_qps90 = epoch_results.back().qps2;
    double scratch_build_sec = 0;
    TuneResult scratch95{0, 0, 0};

    if (skip_scratch) {
        std::cout << "\n[6/6] From-scratch comparison SKIPPED (--skip-scratch)\n";
        adapter.reset();
    } else {
        std::cout << "\n[6/6] From-scratch comparison...\n";
        adapter.reset();
        scratch95 = measure_from_scratch(algorithm, all_vecs, is_active,
                                           query_vecs, k, target95, threads, scratch_build_sec,
                                           gt_dir, "delete_scratch");
    }

    // ---- Print summary ----
    std::cout << "\n" << std::string(80, '=')
              << "\nRESULTS SUMMARY — DELETE-ONLY — " << algorithm
              << "\n" << std::string(80, '=') << "\n";

    std::cout << "\nInitial Build: " << total_n << " vectors, "
              << std::fixed << std::setprecision(2) << build_sec << "s"
              << ", QPS@" << t95 << "=" << std::setprecision(0) << init_qps95
              << ", mem=" << std::setprecision(1) << init_mem << "MB\n";

    std::cout << "\nEpoch | Vectors  | Deletes |  Time(s) |     DPS  | QPS@"
              << t95 << " | ef  | Recall | QPS@" << t90
              << " | ef  | Recall | Mem(MB)\n";
    std::cout << std::string(130, '-') << "\n";
    for (auto& e : epoch_results) {
        std::cout << std::setw(5) << e.epoch << " | "
                  << std::setw(8) << e.index_size << " | "
                  << std::setw(7) << e.num_ops << " | "
                  << std::setw(8) << std::fixed << std::setprecision(2) << e.wall_sec << " | "
                  << std::setw(8) << std::setprecision(0) << e.throughput << " | "
                  << std::setw(8) << e.qps << " | "
                  << std::setw(3) << e.ef << " | "
                  << std::setw(5) << std::setprecision(3) << e.recall << "  | "
                  << std::setw(8) << std::setprecision(0) << e.qps2 << " | "
                  << std::setw(3) << e.ef2 << " | "
                  << std::setw(5) << std::setprecision(3) << e.recall2 << "  | "
                  << std::setw(7) << std::setprecision(1) << e.mem_mb << "\n";
    }

    if (!skip_scratch) {
        std::cout << "\nFrom-scratch build: " << std::setprecision(2) << scratch_build_sec << "s"
                  << "  QPS@" << t95 << "=" << std::setprecision(0) << scratch95.qps
                  << " (ef=" << scratch95.ef << " recall=" << std::setprecision(3) << scratch95.recall << ")\n";
    }

    std::cout << "\n>>> KEY METRICS <<<\n";
    double mem_ratio = init_mem > 0 ? peak_mem / init_mem : 0;
    double avg_dps = 0;
    for (auto& e : epoch_results) avg_dps += e.throughput;
    avg_dps /= epoch_results.size();

    if (!skip_scratch && scratch95.qps > 0) {
        double ratio95 = final_qps95 / scratch95.qps;
        std::cout << "  Retrieval Efficiency @" << t95 << " = "
                  << std::setprecision(3) << ratio95
                  << "  (" << std::setprecision(0) << final_qps95
                  << " / " << scratch95.qps << ")\n";
    } else {
        std::cout << "  Final QPS@" << t95 << " = " << std::setprecision(0) << final_qps95
                  << "  (RE skipped — no from-scratch)\n";
    }
    std::cout << "  Avg Delete Throughput (DPS) = " << std::setprecision(0) << avg_dps << "\n";
    std::cout << "  Peak Memory = " << std::setprecision(1) << peak_mem << " MB"
              << "  |  Initial = " << init_mem << " MB"
              << "  |  Ratio = " << std::setprecision(3) << mem_ratio << "\n";

    std::cout << std::string(80, '=') << "\n";
}

// ===================================================================
// MIXED TEST: sliding window  (delete D + insert I per epoch)
// Supports I >= D  (inserts > deletes, realistic scenario)
// ===================================================================

static void run_mixed_test(const std::string& algorithm,
                            size_t base_n,          // initial index size  (e.g. 1M)
                            size_t delete_per_epoch,
                            size_t insert_per_epoch,
                            size_t epochs,
                            size_t num_queries, size_t k,
                            double target95, double target90,
                            size_t threads,
                            const std::string& gt_dir = "",
                            const std::string& base_path = "datasets/sift/sift_base.fvecs",
                            const std::string& query_path = "datasets/sift/sift_query.fvecs",
                            const std::string& update_path = "",
                            size_t update_offset = 0,
                            bool skip_scratch = false) {

    char t95b[16], t90b[16];
    std::snprintf(t95b, sizeof(t95b), "%.2f", target95);
    std::snprintf(t90b, sizeof(t90b), "%.2f", target90);
    std::string t95(t95b), t90(t90b);

    size_t total_inserts = insert_per_epoch * epochs;
    size_t max_cap       = base_n + total_inserts + 10000;

    std::cout << "\n" << std::string(80, '=')
              << "\nMIXED TEST  (sliding window, " << base_n/1000 << "K initial)\n"
              << "Algorithm: " << algorithm
              << "  |  Threads: " << threads
              << "  |  Epochs: " << epochs
              << "\nPer epoch: delete " << delete_per_epoch
              << "  +  insert " << insert_per_epoch
              << "  (" << (insert_per_epoch > delete_per_epoch ? "inserts > deletes" : "balanced") << ")\n"
              << std::string(80, '=') << "\n";

    // ----- 1. Load data -----
    std::cout << "[1/6] Loading base vectors from " << base_path << "...\n";
    auto base_vecs  = load_vectors(base_path, (int)base_n);
    auto query_vecs = load_vectors(query_path, (int)num_queries);
    size_t dim      = base_vecs[0].size();
    std::cout << "  Loaded " << base_vecs.size() << " base, "
              << query_vecs.size() << " queries (dim=" << dim << ")\n";

    // ----- 2. Generate or load update vectors -----
    std::vector<std::vector<float>> synth_vecs;
    if (!update_path.empty()) {
        std::cout << "[2/6] Loading " << total_inserts << " update vectors from "
                  << update_path;
        if (update_offset > 0)
            std::cout << " (offset=" << update_offset << ", held-out IID)";
        else
            std::cout << " (OOD/external)";
        std::cout << "...\n";
        auto upd_vecs = load_vectors(update_path, (int)total_inserts, update_offset);
        if (upd_vecs.size() < total_inserts) {
            throw std::runtime_error(
                "update file has only " + std::to_string(upd_vecs.size()) +
                " vectors after offset " + std::to_string(update_offset) +
                ", need " + std::to_string(total_inserts));
        }
        synth_vecs = std::move(upd_vecs);
        std::cout << "  Loaded " << synth_vecs.size() << " update vectors (no wrap)\n";
    } else {
        std::cout << "[2/6] Generating " << total_inserts << " synthetic insert vectors...\n";
        generate_synthetic(base_vecs, synth_vecs, total_inserts, 2.0f, 42);
    }

    // all_vecs: [0 .. base_n-1] = base,  [base_n .. ] = synthetic inserts
    std::vector<std::vector<float>> all_vecs(max_cap);
    for (size_t i = 0; i < base_n; ++i)          all_vecs[i]        = base_vecs[i];
    for (size_t i = 0; i < total_inserts; ++i)    all_vecs[base_n+i] = synth_vecs[i];

    std::vector<bool> is_active(max_cap, false);
    for (size_t i = 0; i < base_n; ++i) is_active[i] = true;

    // ----- 3. Build initial index -----
    std::cout << "[3/6] Building initial index (" << base_n << " vectors)...\n";
    auto adapter = AdapterFactory::instance().create_adapter(algorithm);
    if (!adapter) throw std::runtime_error("Unknown algorithm: " + algorithm);

    auto params = make_params(adapter->get_algorithm_name(), max_cap, threads);
    adapter->set_parameters(params);

    Dataset init_ds;
    for (size_t i = 0; i < base_n; ++i)
        init_ds.add_vector(Vector(base_vecs[i]));

    auto t0 = std::chrono::high_resolution_clock::now();
    adapter->build_index(init_ds);
    auto t1 = std::chrono::high_resolution_clock::now();
    double build_sec = std::chrono::duration<double>(t1 - t0).count();
    double init_mem  = vmrss_mb();

    std::cout << "  Build time: " << std::fixed << std::setprecision(2) << build_sec << "s"
              << "  Memory: " << std::setprecision(1) << init_mem << " MB\n";

    // ----- 4. Initial GT + QPS -----
    std::cout << "[4/6] Initial quality evaluation...\n";
    auto gt0   = get_or_compute_gt(all_vecs, is_active, query_vecs, k, threads,
                                    gt_dir, "mixed_initial");
    auto res95 = tune_ef(adapter.get(), query_vecs, gt0, k, target95, threads);
    auto res90 = tune_ef(adapter.get(), query_vecs, gt0, k, target90, threads);
    std::cout << "  @" << t95 << " recall: ef=" << res95.ef
              << " recall=" << std::setprecision(3) << res95.recall
              << " QPS=" << std::setprecision(0) << res95.qps << "\n";
    std::cout << "  @" << t90 << " recall: ef=" << res90.ef
              << " recall=" << std::setprecision(3) << res90.recall
              << " QPS=" << std::setprecision(0) << res90.qps << "\n";

    double init_qps95 = res95.qps;
    double peak_mem   = init_mem;

    // sliding window front pointer
    size_t window_front = 0;          // next ID to delete
    size_t next_insert  = base_n;     // next synthetic ID to insert

    // ----- 5. Epoch loop -----
    std::cout << "\n[5/6] Running " << epochs << " mixed epochs...\n";
    std::vector<EpochResult> epoch_results;

    for (size_t ep = 0; ep < epochs; ++ep) {
        std::cout << "\n--- Epoch " << (ep+1) << "/" << epochs
                  << " : delete " << delete_per_epoch
                  << " + insert " << insert_per_epoch
                  << " (front=" << window_front << ") ---\n";

        // --- DELETE ---
        std::vector<size_t> del_ids;
        del_ids.reserve(delete_per_epoch);
        for (size_t i = 0; i < delete_per_epoch; ++i)
            del_ids.push_back(window_front + i);

        auto del_t0 = std::chrono::high_resolution_clock::now();
        try { do_batch_delete(adapter.get(), del_ids); }
        catch (const std::exception& e) {
            std::cerr << "delete exception: " << e.what() << "\n";
            for (size_t id : del_ids) {
                try { adapter->delete_vector(id); }
                catch (...) {}
            }
        }
        auto del_t1 = std::chrono::high_resolution_clock::now();
        double del_sec = std::chrono::duration<double>(del_t1 - del_t0).count();
        double dps     = delete_per_epoch / del_sec;

        for (size_t id : del_ids) is_active[id] = false;
        window_front += delete_per_epoch;

        // --- INSERT ---
        size_t ins_start = next_insert;
        size_t ins_end   = next_insert + insert_per_epoch;

        auto ins_t0 = std::chrono::high_resolution_clock::now();
        parallel_insert_range(adapter.get(), all_vecs, is_active,
                              ins_start, ins_end, threads);
        auto ins_t1 = std::chrono::high_resolution_clock::now();
        double ins_sec = std::chrono::duration<double>(ins_t1 - ins_t0).count();
        double ips     = insert_per_epoch / ins_sec;

        next_insert += insert_per_epoch;

        double mem_now = vmrss_mb();
        if (mem_now > peak_mem) peak_mem = mem_now;

        size_t n_active = 0;
        for (size_t i = 0; i < max_cap; ++i) if (is_active[i]) ++n_active;

        std::cout << "  Delete: " << std::fixed << std::setprecision(2)
                  << del_sec << "s  DPS=" << std::setprecision(0) << dps << "\n";
        std::cout << "  Insert: " << std::setprecision(2) << ins_sec
                  << "s  IPS=" << std::setprecision(0) << ips << "\n";
        std::cout << "  Active=" << n_active << "  Mem=" << std::setprecision(1) << mem_now << "MB\n";

        // GT + QPS
        auto gt = get_or_compute_gt(all_vecs, is_active, query_vecs, k, threads,
                                     gt_dir, "mixed_epoch" + std::to_string(ep+1));

        auto r95 = tune_ef(adapter.get(), query_vecs, gt, k, target95, threads);
        auto r90 = tune_ef(adapter.get(), query_vecs, gt, k, target90, threads);

        std::cout << "  @" << t95 << ": ef=" << r95.ef << " recall="
                  << std::setprecision(3) << r95.recall << " QPS="
                  << std::setprecision(0) << r95.qps << "\n";
        std::cout << "  @" << t90 << ": ef=" << r90.ef << " recall="
                  << std::setprecision(3) << r90.recall << " QPS="
                  << std::setprecision(0) << r90.qps << "\n";

        // Store combined throughput (weighted by ops count)
        double total_ops = delete_per_epoch + insert_per_epoch;
        double total_sec = del_sec + ins_sec;
        double combined_throughput = total_ops / total_sec;

        EpochResult er;
        er.epoch       = (int)(ep+1);
        er.num_ops     = total_ops;
        er.wall_sec    = total_sec;
        er.throughput  = combined_throughput;
        er.ef          = r95.ef;
        er.recall      = r95.recall;
        er.qps         = r95.qps;
        er.mem_mb      = mem_now;
        er.index_size  = n_active;
        er.ef2         = r90.ef;
        er.recall2     = r90.recall;
        er.qps2        = r90.qps;

        // Attach per-epoch IPS/DPS for printing
        // (reuse num_ops field as total; print separately below)
        epoch_results.push_back(er);

        // Print per-epoch IPS/DPS for visibility
        std::cout << "  EPOCH " << (ep+1) << " SUMMARY: IPS=" << std::setprecision(0) << ips
                  << "  DPS=" << dps << "  combined_ops/s=" << combined_throughput << "\n";
    }

    // ----- 6. From-scratch comparison -----
    double final_qps95 = epoch_results.back().qps;
    adapter.reset();

    double scratch_build_sec = 0;
    TuneResult scratch95{0, 0, 0};
    if (skip_scratch) {
        std::cout << "\n[6/6] From-scratch comparison SKIPPED (--skip-scratch)\n";
    } else {
        std::cout << "\n[6/6] From-scratch comparison...\n";
        scratch95 = measure_from_scratch(algorithm, all_vecs, is_active,
                                           query_vecs, k, target95, threads, scratch_build_sec,
                                           gt_dir, "mixed_scratch");
    }

    // ----- Print summary -----
    std::cout << "\n" << std::string(80, '=')
              << "\nRESULTS SUMMARY — MIXED — " << algorithm
              << "\n" << std::string(80, '=') << "\n";

    std::cout << "\nInitial Build: " << base_n << " vectors, "
              << std::fixed << std::setprecision(2) << build_sec << "s, "
              << "QPS@" << t95 << "=" << std::setprecision(0) << init_qps95
              << ", mem=" << std::setprecision(1) << init_mem << "MB\n";
    std::cout << "Per epoch: delete=" << delete_per_epoch
              << "  insert=" << insert_per_epoch << "\n";

    std::cout << "\nEpoch | Vectors  | TotalOps|  Time(s) | Ops/s    | QPS@"
              << t95 << " | ef  | Recall | QPS@" << t90
              << " | ef  | Recall | Mem(MB)\n";
    std::cout << std::string(130, '-') << "\n";
    for (auto& e : epoch_results) {
        std::cout << std::setw(5) << e.epoch << " | "
                  << std::setw(8) << e.index_size << " | "
                  << std::setw(7) << e.num_ops << " | "
                  << std::setw(8) << std::fixed << std::setprecision(2) << e.wall_sec << " | "
                  << std::setw(8) << std::setprecision(0) << e.throughput << " | "
                  << std::setw(8) << e.qps << " | "
                  << std::setw(3) << e.ef << " | "
                  << std::setw(5) << std::setprecision(3) << e.recall << "  | "
                  << std::setw(8) << std::setprecision(0) << e.qps2 << " | "
                  << std::setw(3) << e.ef2 << " | "
                  << std::setw(5) << std::setprecision(3) << e.recall2 << "  | "
                  << std::setw(7) << std::setprecision(1) << e.mem_mb << "\n";
    }

    if (!skip_scratch) {
        std::cout << "\nFrom-scratch build: " << std::setprecision(2) << scratch_build_sec << "s"
                  << "  QPS@" << t95 << "=" << std::setprecision(0) << scratch95.qps
                  << " (ef=" << scratch95.ef << " recall=" << std::setprecision(3) << scratch95.recall << ")\n";
    }

    std::cout << "\n>>> KEY METRICS <<<\n";
    double mem_ratio = init_mem > 0 ? peak_mem / init_mem : 0;
    double avg_ips = 0, avg_dps = 0;
    for (auto& e : epoch_results) {
        // Re-derive per-epoch IPS/DPS — note: wall_sec = del_sec + ins_sec
        // We stored combined throughput; IPS and DPS are reported in epoch output above.
        // For summary, derive from throughput × ratio of insert/delete fractions:
        double frac_i = double(insert_per_epoch) / double(delete_per_epoch + insert_per_epoch);
        double frac_d = 1.0 - frac_i;
        avg_ips += e.throughput / frac_d * frac_i;  // approximate
        avg_dps += e.throughput / frac_i * frac_d;
    }
    avg_ips /= epoch_results.size();
    avg_dps /= epoch_results.size();

    if (!skip_scratch && scratch95.qps > 0) {
        double ratio95 = final_qps95 / scratch95.qps;
        std::cout << "  Retrieval Efficiency @" << t95 << " = "
                  << std::setprecision(3) << ratio95
                  << "  (" << std::setprecision(0) << final_qps95
                  << " / " << scratch95.qps << ")\n";
    } else {
        std::cout << "  Final QPS@" << t95 << " = " << std::setprecision(0) << final_qps95
                  << "  (RE skipped — no from-scratch)\n";
    }
    std::cout << "  Approx Avg IPS = " << std::setprecision(0) << avg_ips
              << "  |  Approx Avg DPS = " << avg_dps << "\n";
    std::cout << "  Peak Memory = " << std::setprecision(1) << peak_mem << " MB"
              << "  |  Initial = " << init_mem << " MB"
              << "  |  Ratio = " << std::setprecision(3) << mem_ratio << "\n";

    std::cout << std::string(80, '=') << "\n";
}

// ===================================================================
// main
// ===================================================================

// ===================================================================
// Scratch-only test: skip epochs, compute final active set, build
// from scratch and measure QPS.  Useful for re-running the from-scratch
// baseline after fixing capacity parameters.
// ===================================================================

static void run_scratch_only_test(const std::string& algorithm,
                                   const std::string& mode,
                                   size_t base_n,
                                   size_t update_n,
                                   size_t delete_per_epoch,
                                   size_t insert_per_epoch,
                                   size_t epochs,
                                   size_t num_queries, size_t k,
                                   double target95, size_t threads,
                                   const std::string& gt_dir,
                                   const std::string& base_path,
                                   const std::string& query_path,
                                   const std::string& update_path) {
    char t95b[16];
    std::snprintf(t95b, sizeof(t95b), "%.2f", target95);
    std::string t95(t95b);

    std::cout << "\n[SCRATCH-ONLY] mode=" << mode << "  algorithm=" << algorithm << "\n";

    // 1. Load base + queries
    auto base_vecs  = load_vectors(base_path, (int)base_n);
    auto query_vecs = load_vectors(query_path, (int)num_queries);
    std::cout << "  Loaded " << base_vecs.size() << " base, "
              << query_vecs.size() << " queries (dim=" << base_vecs[0].size() << ")\n";

    // 2. Build update vectors (synthetic or OOD)
    std::vector<std::vector<float>> synth_vecs;
    size_t total_inserts = 0;

    if (mode == "insert") {
        total_inserts = update_n;
    } else if (mode == "delete") {
        total_inserts = 0;   // delete mode: base starts at base_n + update_n, no inserts
    } else { // mixed
        total_inserts = insert_per_epoch * epochs;
    }

    if (total_inserts > 0) {
        if (!update_path.empty()) {
            synth_vecs = load_vectors(update_path, (int)total_inserts);
            // Wrap if needed
            if (synth_vecs.size() < total_inserts) {
                size_t orig = synth_vecs.size();
                synth_vecs.resize(total_inserts);
                for (size_t i = orig; i < total_inserts; ++i)
                    synth_vecs[i] = synth_vecs[i % orig];
            }
        } else {
            generate_synthetic(base_vecs, synth_vecs, total_inserts, 2.0f, 42);
        }
        std::cout << "  Prepared " << total_inserts << " update vectors\n";
    }

    // 3. Compute active vector set after all epochs (without running them)
    std::vector<std::vector<float>> all_vecs;
    std::vector<bool> is_active;

    if (mode == "insert") {
        // Insert: start with base_n, insert total_inserts over epochs
        size_t total_cap = base_n + total_inserts;
        all_vecs.resize(total_cap);
        for (size_t i = 0; i < base_n; ++i)          all_vecs[i]        = base_vecs[i];
        for (size_t i = 0; i < total_inserts; ++i)    all_vecs[base_n+i] = synth_vecs[i];
        is_active.resize(total_cap, false);
        // After all epochs: all base + all insert vectors are active
        for (size_t i = 0; i < total_cap; ++i) is_active[i] = true;
    } else if (mode == "delete") {
        // Delete: start with base_n + update_n vectors, delete synth from base_n upward
        size_t total_n = base_n + update_n;
        all_vecs.resize(total_n);
        auto extra_vecs = std::vector<std::vector<float>>();
        generate_synthetic(base_vecs, extra_vecs, update_n, 2.0f, 42);
        for (size_t i = 0; i < base_n; ++i)     all_vecs[i]        = base_vecs[i];
        for (size_t i = 0; i < update_n; ++i)    all_vecs[base_n+i] = extra_vecs[i];
        is_active.resize(total_n, true);
        // After all epochs: synth vectors [base_n .. base_n+update_n) are deleted
        // Only base vectors [0..base_n) remain active
        for (size_t i = base_n; i < total_n; ++i) is_active[i] = false;
    } else { // mixed
        size_t total_deletes = delete_per_epoch * epochs;
        size_t max_cap = base_n + total_inserts + 10000;
        all_vecs.resize(max_cap);
        for (size_t i = 0; i < base_n; ++i)          all_vecs[i]        = base_vecs[i];
        for (size_t i = 0; i < total_inserts; ++i)    all_vecs[base_n+i] = synth_vecs[i];
        is_active.resize(max_cap, false);
        // Simulate: start with base_n active, then per epoch: delete oldest, insert new
        // After 5 epochs: deleted first total_deletes, inserted first total_inserts
        // Active = [total_deletes .. base_n-1] (surviving base) + [base_n .. base_n+total_inserts-1] (all inserts)
        for (size_t i = total_deletes; i < base_n; ++i) is_active[i] = true;
        for (size_t i = base_n; i < base_n + total_inserts; ++i) is_active[i] = true;
    }

    size_t n_active = 0;
    for (auto a : is_active) if (a) n_active++;
    std::cout << "  Active vectors after " << epochs << " epochs: " << n_active << "\n";

    // 4. Determine GT label
    std::string gt_label;
    if (mode == "insert")     gt_label = "insert_scratch";
    else if (mode == "delete") gt_label = "delete_scratch";
    else                       gt_label = "mixed_scratch";

    // 5. Build from scratch and measure
    double scratch_build_sec = 0;
    auto result = measure_from_scratch(algorithm, all_vecs, is_active,
                                        query_vecs, k, target95, threads,
                                        scratch_build_sec, gt_dir, gt_label);

    std::cout << "\n[SCRATCH-ONLY RESULT] " << algorithm << " / " << mode << "\n"
              << "  Active vectors: " << n_active << "\n"
              << "  Build time: " << std::fixed << std::setprecision(2) << scratch_build_sec << "s\n"
              << "  QPS@" << t95 << " = " << std::setprecision(0) << result.qps
              << "  (ef=" << result.ef << ", recall=" << std::setprecision(3) << result.recall << ")\n";
}

int main(int argc, char* argv[]) {
    // Force line-buffered stdout so output appears immediately even through pipes (| tee)
    setvbuf(stdout, nullptr, _IOLBF, 0);

    std::string algorithm  = "hnsw";
    std::string mode       = "insert";  // "insert", "delete", or "mixed"
    size_t base_n          = 1000000;   // 1M SIFT base
    size_t update_n        = 1000000;   // 1M inserts or deletes
    size_t epochs          = 5;
    size_t num_queries     = 1000;
    size_t k               = 10;
    double target95        = 0.95;
    double target90        = 0.90;
    size_t threads         = 48;
    size_t delete_per_epoch = 0;   // for mixed mode (0 = auto = update_n/epochs)
    size_t insert_per_epoch = 0;   // for mixed mode (0 = auto = update_n/epochs)
    std::string gt_dir;            // GT cache directory (shared across algorithms)
    std::string base_path  = "datasets/sift/sift_base.fvecs";
    std::string query_path = "datasets/sift/sift_query.fvecs";
    std::string update_path;           // OOD / held-out update vectors (optional)
    size_t update_offset = 0;          // skip this many vectors in update_path
    std::string save_index_path;       // save initial index after build
    std::string load_index_path;       // load initial index instead of build
    bool scratch_only = false;         // If true, skip epochs and only run from-scratch build
    bool skip_scratch = false;         // Skip from-scratch RE comparison

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--algorithm"  && i+1 < argc) algorithm  = argv[++i];
        else if (a == "--mode"              && i+1 < argc) mode             = argv[++i];
        else if (a == "--base-size"         && i+1 < argc) base_n           = std::stoull(argv[++i]);
        else if (a == "--update-size"       && i+1 < argc) update_n         = std::stoull(argv[++i]);
        else if (a == "--epochs"            && i+1 < argc) epochs           = std::stoull(argv[++i]);
        else if (a == "--queries"           && i+1 < argc) num_queries      = std::stoull(argv[++i]);
        else if (a == "--k"                 && i+1 < argc) k                = std::stoull(argv[++i]);
        else if (a == "--target95"          && i+1 < argc) target95         = std::stod(argv[++i]);
        else if (a == "--target90"          && i+1 < argc) target90         = std::stod(argv[++i]);
        else if (a == "--threads"           && i+1 < argc) threads          = std::stoull(argv[++i]);
        else if (a == "--delete-per-epoch"  && i+1 < argc) delete_per_epoch = std::stoull(argv[++i]);
        else if (a == "--insert-per-epoch"  && i+1 < argc) insert_per_epoch = std::stoull(argv[++i]);
        else if (a == "--gt-dir"            && i+1 < argc) gt_dir           = argv[++i];
        else if (a == "--base-path"         && i+1 < argc) base_path        = argv[++i];
        else if (a == "--query-path"        && i+1 < argc) query_path       = argv[++i];
        else if (a == "--update-path"       && i+1 < argc) update_path      = argv[++i];
        else if (a == "--update-offset"     && i+1 < argc) update_offset    = std::stoull(argv[++i]);
        else if (a == "--save-index"        && i+1 < argc) save_index_path  = argv[++i];
        else if (a == "--load-index"        && i+1 < argc) load_index_path  = argv[++i];
        else if (a == "--scratch-only") scratch_only = true;
        else if (a == "--skip-scratch") skip_scratch = true;
        else if (a == "--help") {
            std::cout << "Usage: update_benchmark [options]\n"
                      << "  --algorithm <name>          Algorithm (hnsw, mnru, wolverine, greator, ipdiskann, lmdiskann, diskann, cleann)\n"
                      << "  --mode <mode>               insert | delete | mixed\n"
                      << "  --base-size <n>             Initial index size (default: 1000000)\n"
                      << "  --update-size <n>           Total inserts or deletes (default: 1000000)\n"
                      << "  --epochs <n>                Number of epochs (default: 5)\n"
                      << "  --queries <n>               Number of query vectors (default: 1000)\n"
                      << "  --k <n>                     k for recall@k (default: 10)\n"
                      << "  --target95 <f>              Primary recall target (default: 0.95)\n"
                      << "  --target90 <f>              Secondary recall target (default: 0.90)\n"
                      << "  --threads <n>               Number of search threads (default: 48)\n"
                      << "  --delete-per-epoch <n>      [mixed] deletes per epoch (default: update_size/epochs)\n"
                      << "  --insert-per-epoch <n>      [mixed] inserts per epoch (default: update_size/epochs)\n"
                      << "                              Use insert-per-epoch > delete-per-epoch for realistic scenario\n"
                      << "  --gt-dir <path>             Directory to cache ground truth (shared across algorithms)\n"
                      << "  --base-path <path>          Path to base vectors (.fvecs or .fbin)\n"
                      << "  --query-path <path>         Path to query vectors (.fvecs or .fbin)\n"
                      << "  --update-path <path>        Path to update vectors (held-out IID or OOD)\n"
                      << "  --update-offset <n>         Skip n vectors in update-path (e.g. 10M for LAION [10M,20M))\n"
                      << "  --save-index <path>         After initial build, save index for reuse\n"
                      << "  --load-index <path>         Load initial index instead of building\n"
                      << "  --skip-scratch              Skip from-scratch RE comparison\n"
                      << "  --scratch-only               Skip epochs, only build from scratch and measure QPS\n";
            return 0;
        }
    }

    // Cap OpenMP default pool to --threads (adapters may still set num_threads clause)
    omp_set_num_threads(static_cast<int>(threads));
    omp_set_dynamic(0);

    // Normalize algorithm names
    auto to_lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), ::tolower);
        return s;
    };
    // Normalize to lowercase factory keys used by REGISTER_ADAPTER
    std::string algo_lc = to_lower(algorithm);
    if (algo_lc == "hnsw")                                       algorithm = "hnsw";
    else if (algo_lc == "mn-ru"  || algo_lc == "mnru")            algorithm = "mnru";
    else if (algo_lc == "wolverine")                              algorithm = "wolverine";
    else if (algo_lc == "greator")                                algorithm = "greator";
    else if (algo_lc == "ip-diskann" || algo_lc == "ipdiskann")   algorithm = "ipdiskann";
    else if (algo_lc == "lm-diskann" || algo_lc == "lmdiskann")   algorithm = "lmdiskann";
    else if (algo_lc == "diskann")                                algorithm = "diskann";
    else if (algo_lc == "cleann")                                 algorithm = "cleann";

    std::cout << "========================================\n";
    std::cout << "Update Benchmark\n";
    std::cout << "========================================\n";
    std::cout << "Algorithm:   " << algorithm << "\n";
    std::cout << "Mode:        " << mode << "\n";
    std::cout << "Base size:   " << base_n << "\n";
    std::cout << "Update size: " << update_n << "\n";
    std::cout << "Epochs:      " << epochs << "\n";
    std::cout << "Queries:     " << num_queries << "\n";
    std::cout << "k:           " << k << "\n";
    std::cout << "Target95:    " << target95 << "\n";
    std::cout << "Target90:    " << target90 << "\n";
    std::cout << "Threads:     " << threads << "\n";
    std::cout << "Base path:   " << base_path << "\n";
    std::cout << "Query path:  " << query_path << "\n";
    if (!update_path.empty()) {
        std::cout << "Update path: " << update_path;
        if (update_offset > 0)
            std::cout << " (offset=" << update_offset << ", held-out)";
        std::cout << "\n";
    }
    if (!save_index_path.empty())
        std::cout << "Save index:  " << save_index_path << "\n";
    if (!load_index_path.empty())
        std::cout << "Load index:  " << load_index_path << "\n";
    if (skip_scratch)
        std::cout << "Scratch:     SKIPPED\n";
    if (!gt_dir.empty())
        std::cout << "GT cache:    " << gt_dir << "\n";

    std::cout << "\nAvailable algorithms: ";
    for (auto& a : AdapterFactory::instance().get_available_algorithms())
        std::cout << a << " ";
    std::cout << "\n\n";

    try {
        if (scratch_only) {
            size_t dpe = (delete_per_epoch > 0) ? delete_per_epoch : update_n / epochs;
            size_t ipe = (insert_per_epoch > 0) ? insert_per_epoch : update_n / epochs;
            run_scratch_only_test(algorithm, mode, base_n, update_n,
                                   dpe, ipe, epochs,
                                   num_queries, k, target95, threads,
                                   gt_dir, base_path, query_path, update_path);
        } else if (mode == "insert") {
            run_insert_test(algorithm, base_n, update_n, epochs,
                            num_queries, k, target95, target90, threads, gt_dir,
                            base_path, query_path, update_path, update_offset,
                            save_index_path, load_index_path, skip_scratch);
        } else if (mode == "delete") {
            run_delete_test(algorithm, base_n, update_n, epochs,
                            num_queries, k, target95, target90, threads, gt_dir,
                            base_path, query_path, update_path, update_offset,
                            load_index_path, skip_scratch);
        } else if (mode == "mixed") {
            // Default: balanced (D == I == update_n/epochs)
            size_t dpe = (delete_per_epoch > 0) ? delete_per_epoch : update_n / epochs;
            size_t ipe = (insert_per_epoch > 0) ? insert_per_epoch : update_n / epochs;
            // Ensure all_vecs capacity is consistent: base_n + ipe*epochs
            run_mixed_test(algorithm, base_n, dpe, ipe, epochs,
                           num_queries, k, target95, target90, threads, gt_dir,
                           base_path, query_path, update_path, update_offset,
                           skip_scratch);
        } else {
            std::cerr << "Unknown mode: " << mode << " (use insert, delete, or mixed)\n";
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
