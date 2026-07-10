/**
 * DEEP10M Dynamic Benchmark
 * 
 * Tests all algorithms on 10M Deep vectors with 10% per-cycle updates.
 * - Loads data once, precomputes GT once per cycle state, shares across algorithms.
 * - Properly sets parameters for each adapter at 10M scale.
 * - Uses set_ef_search() + set_parameters() for maximum compatibility.
 * - Reports: Delete(ms) | Insert(ms) | QPS | Recall@10 | Memory(MB) | Degree stats
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include <algorithm>
#include <iomanip>
#include <memory>
#include <unordered_set>
#include <unordered_map>
#include <cmath>
#include <cstring>
#include <thread>
#include <numeric>
#include <sys/resource.h>
#include <omp.h>

#include "../include/vector_index_adapter.hpp"

using namespace vub;

// ============================================================================
// Configuration
// ============================================================================
struct Config {
    size_t initial_size   = 10000000;  // 10M
    size_t update_size    = 1000000;   // 1M = 10% of 10M
    size_t num_cycles     = 5;
    size_t num_queries    = 1000;
    size_t k              = 10;
    double target_recall  = 0.95;
    size_t search_threads = 32;
    size_t gt_threads     = 64;
    std::string base_path = "/data/share/users/pqyin/data/deep/base.1B.fbin";
    std::string query_path = "datasets/deep10M/query.1K.fbin";
    std::string gt_cache_dir = "results/deep10M/gt_cache";
    std::vector<std::string> algorithms;
};

// ============================================================================
// Timing utility
// ============================================================================
static double get_time_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::high_resolution_clock::now().time_since_epoch()).count();
}

static double get_memory_mb() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss / 1024.0;
}

// ============================================================================
// Data Loading (FBIN format)
// ============================================================================
struct FlatVectors {
    std::vector<float> data;  // [n * dim]
    size_t n = 0;
    size_t dim = 0;

    const float* row(size_t i) const { return data.data() + i * dim; }
    float* row(size_t i) { return data.data() + i * dim; }
};

FlatVectors load_fbin(const std::string& filename, size_t max_n = 0) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open: " + filename);

    int32_t n_file, d;
    file.read(reinterpret_cast<char*>(&n_file), 4);
    file.read(reinterpret_cast<char*>(&d), 4);

    size_t n = max_n > 0 ? std::min((size_t)n_file, max_n) : (size_t)n_file;
    std::cout << "  Loading " << filename << ": " << n_file << " available, loading " << n
              << " vectors (dim=" << d << ")...\n";

    FlatVectors fv;
    fv.n = n;
    fv.dim = d;
    fv.data.resize(n * d);

    // Read in chunks for progress
    size_t chunk = 1000000;
    for (size_t start = 0; start < n; start += chunk) {
        size_t cnt = std::min(chunk, n - start);
        file.read(reinterpret_cast<char*>(fv.data.data() + start * d), cnt * d * sizeof(float));
        if ((start + cnt) % 1000000 == 0 || start + cnt == n) {
            std::cout << "    " << (start + cnt) / 1000000 << "M loaded\n";
        }
    }
    return fv;
}

// ============================================================================
// Ground Truth Computation (flat arrays, OMP with gt_threads)
// ============================================================================
struct GroundTruth {
    std::vector<std::vector<uint32_t>> ids;   // [num_queries][k]
    std::vector<std::vector<float>> dists;    // [num_queries][k]
};

GroundTruth compute_groundtruth(
    const float* queries, size_t nq, size_t dim,
    const float* base, const size_t* base_ids, size_t nb,
    size_t k, size_t nthreads)
{
    std::cout << "  Computing GT: " << nq << " queries × " << nb << " vectors ("
              << nthreads << " threads)... " << std::flush;
    auto t0 = std::chrono::high_resolution_clock::now();

    GroundTruth gt;
    gt.ids.resize(nq);
    gt.dists.resize(nq);

    #pragma omp parallel for schedule(dynamic, 10) num_threads(nthreads)
    for (size_t q = 0; q < nq; q++) {
        const float* qvec = queries + q * dim;

        // Compute all distances
        std::vector<std::pair<float, uint32_t>> cands(nb);
        for (size_t i = 0; i < nb; i++) {
            const float* bvec = base + i * dim;
            float dist = 0.0f;
            for (size_t d = 0; d < dim; d++) {
                float diff = qvec[d] - bvec[d];
                dist += diff * diff;
            }
            cands[i] = {dist, (uint32_t)base_ids[i]};
        }

        size_t topk = std::min(k, nb);
        std::partial_sort(cands.begin(), cands.begin() + topk, cands.end());

        gt.ids[q].resize(topk);
        gt.dists[q].resize(topk);
        for (size_t i = 0; i < topk; i++) {
            gt.ids[q][i] = cands[i].second;
            gt.dists[q][i] = cands[i].first;
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "Done (" << std::fixed << std::setprecision(1) << sec << "s)\n";

    // Print sample GT info for verification
    if (nq > 0 && gt.ids[0].size() > 0) {
        std::cout << "    Sample: query[0] top-1 ID=" << gt.ids[0][0]
                  << " dist=" << std::setprecision(4) << gt.dists[0][0]
                  << ", top-" << std::min(k, gt.ids[0].size()) << " dist="
                  << gt.dists[0][std::min(k, gt.ids[0].size()) - 1] << "\n";
    }

    return gt;
}

// ============================================================================
// Save/Load GT cache
// ============================================================================
void save_gt(const GroundTruth& gt, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    uint32_t nq = gt.ids.size();
    uint32_t k = nq > 0 ? gt.ids[0].size() : 0;
    f.write(reinterpret_cast<const char*>(&nq), 4);
    f.write(reinterpret_cast<const char*>(&k), 4);
    for (size_t q = 0; q < nq; q++) {
        f.write(reinterpret_cast<const char*>(gt.ids[q].data()), k * 4);
        f.write(reinterpret_cast<const char*>(gt.dists[q].data()), k * 4);
    }
}

GroundTruth load_gt(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open GT cache: " + path);
    uint32_t nq, k;
    f.read(reinterpret_cast<char*>(&nq), 4);
    f.read(reinterpret_cast<char*>(&k), 4);
    GroundTruth gt;
    gt.ids.resize(nq);
    gt.dists.resize(nq);
    for (size_t q = 0; q < nq; q++) {
        gt.ids[q].resize(k);
        gt.dists[q].resize(k);
        f.read(reinterpret_cast<char*>(gt.ids[q].data()), k * 4);
        f.read(reinterpret_cast<char*>(gt.dists[q].data()), k * 4);
    }
    return gt;
}

bool gt_cache_exists(const std::string& path) {
    std::ifstream f(path);
    return f.good();
}

// ============================================================================
// Recall & QPS measurement
// ============================================================================
void set_search_ef(VectorIndexAdapter* adapter, size_t ef) {
    // Use the virtual set_ef_search() which each adapter implements correctly:
    //   HNSW: sets ef_search_ and calls index_->setEf(ef)
    //   CleANN/Greator: sets L_ (shared build/search param)
    //   DiskANN: sets search_L_ (dedicated search param)
    adapter->set_ef_search(ef);
    // NOTE: Do NOT call set_parameters with "L" here!
    // CleANN/Greator use a single L_ for both build and search.
    // Setting "L" via set_parameters would also change insert/delete L.
}

struct PerfResult {
    double recall = 0;
    double qps = 0;
    size_t ef = 0;
};

PerfResult measure_perf(VectorIndexAdapter* adapter,
                        const FlatVectors& queries,
                        const GroundTruth& gt,
                        size_t k, size_t ef, size_t nthreads)
{
    set_search_ef(adapter, ef);

    omp_set_num_threads(nthreads);

    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<std::vector<size_t>> results(queries.n);
    // Sequential search for accurate QPS measurement
    for (size_t i = 0; i < queries.n; i++) {
        Vector q(std::vector<float>(queries.row(i), queries.row(i) + queries.dim));
        auto sr = adapter->search(q, k);
        results[i] = sr.neighbors;
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    // Compute recall
    size_t total_found = 0, total_expected = 0;
    for (size_t i = 0; i < queries.n && i < gt.ids.size(); i++) {
        std::unordered_set<uint32_t> gt_set(gt.ids[i].begin(), gt.ids[i].end());
        for (size_t j = 0; j < results[i].size() && j < k; j++) {
            uint32_t rid = (uint32_t)results[i][j];
            if (gt_set.count(rid)) total_found++;
        }
        total_expected += std::min(k, gt.ids[i].size());
    }

    PerfResult pr;
    pr.recall = total_expected > 0 ? (double)total_found / total_expected : 0;
    pr.qps = queries.n / elapsed;
    pr.ef = ef;
    return pr;
}

// Binary search for target recall
PerfResult tune_for_recall(VectorIndexAdapter* adapter,
                           const FlatVectors& queries,
                           const GroundTruth& gt,
                           size_t k, double target,
                           size_t nthreads)
{
    // First check if max ef is achievable
    auto max_pr = measure_perf(adapter, queries, gt, k, 1000, nthreads);
    std::cout << "    ef=1000: recall=" << std::fixed << std::setprecision(3) << max_pr.recall
              << " QPS=" << std::setprecision(0) << max_pr.qps << "\n";

    if (max_pr.recall < target) {
        std::cout << "    ⚠️  Max ef=1000 recall=" << std::setprecision(3) << max_pr.recall
                  << " < target=" << target << ", using ef=1000\n";
        max_pr.ef = 1000;
        return max_pr;
    }

    // Binary search
    int lo = k, hi = 1000;
    PerfResult best = max_pr;
    best.ef = hi;

    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        auto pr = measure_perf(adapter, queries, gt, k, mid, nthreads);
        if (pr.recall >= target) {
            best = pr;
            best.ef = mid;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }

    // Final measurement at best ef
    auto final_pr = measure_perf(adapter, queries, gt, k, best.ef, nthreads);
    final_pr.ef = best.ef;
    return final_pr;
}

// ============================================================================
// Algorithm parameter configuration for 10M scale
// ============================================================================
void configure_for_10M(const std::string& algo_name) {
    // Parameters are set before build_index via set_parameters
    // The adapters auto-adjust in build_index, but we ensure proper max_points/max_elements
}

std::unordered_map<std::string, std::string> get_10M_params(const std::string& algo_name, size_t dim) {
    std::unordered_map<std::string, std::string> params;

    size_t max_pts = 16000000;  // 10M initial + 5 cycles × 1M = 15M, +1M buffer

    if (algo_name == "hnsw") {
        params["max_elements"] = std::to_string(max_pts);
        params["M"] = "16";
        params["ef_construction"] = "200";
        params["ef_search"] = "200";
        params["metric"] = "L2";
    } else if (algo_name == "wolverine") {
        params["max_elements"] = std::to_string(max_pts);
        params["M"] = "16";
        params["ef_construction"] = "200";
        params["metric"] = "L2";
    } else if (algo_name == "mnru") {
        params["max_elements"] = std::to_string(max_pts);
        params["M"] = "16";
        params["ef_construction"] = "200";
        params["metric"] = "L2";
    } else if (algo_name == "cleann" || algo_name == "diskann") {
        params["max_points"] = std::to_string(max_pts);
        params["max_vectors"] = std::to_string(max_pts);  // some adapters use this
        params["R"] = "64";
        params["max_degree"] = "64";
        params["L"] = "100";
        params["num_threads"] = "64";
        params["construction_threads"] = "64";
        params["metric"] = "L2";
    } else if (algo_name == "greator" || algo_name == "ipdiskann" || algo_name == "lmdiskann") {
        params["max_points"] = std::to_string(max_pts);
        params["max_vectors"] = std::to_string(max_pts);
        params["R"] = "64";
        params["max_degree"] = "64";
        params["L"] = "100";
        params["num_threads"] = "96";
        params["construction_threads"] = "96";
        params["metric"] = "L2";
    }

    return params;
}

// ============================================================================
// Active vector set management (flat array for fast GT)
// ============================================================================
struct ActiveSet {
    std::vector<float> data;    // flat [n * dim]
    std::vector<size_t> ids;    // ID for each vector
    size_t n = 0;
    size_t dim = 0;

    void init(const FlatVectors& base, size_t count) {
        dim = base.dim;
        n = count;
        data.resize(n * dim);
        ids.resize(n);
        std::memcpy(data.data(), base.data.data(), n * dim * sizeof(float));
        for (size_t i = 0; i < n; i++) ids[i] = i;
    }

    // Remove first `count` vectors (by position, not ID)
    // Add `count` new vectors from `src` starting at `src_offset`
    void update_cycle(const FlatVectors& base, size_t src_offset,
                      size_t del_count, size_t ins_count,
                      size_t new_id_start,
                      std::vector<size_t>& deleted_ids,
                      std::vector<size_t>& inserted_ids,
                      std::vector<size_t>& inserted_base_idx) {
        // Identify vectors to delete (first del_count by current order position)
        // We delete the oldest vectors (smallest IDs)
        // Sort by ID to find the smallest ones
        std::vector<size_t> sorted_idx(n);
        std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
        std::sort(sorted_idx.begin(), sorted_idx.end(),
                  [&](size_t a, size_t b) { return ids[a] < ids[b]; });

        // Collect deleted IDs
        deleted_ids.clear();
        std::unordered_set<size_t> del_set;
        for (size_t i = 0; i < del_count && i < n; i++) {
            deleted_ids.push_back(ids[sorted_idx[i]]);
            del_set.insert(sorted_idx[i]);
        }

        // Build new arrays without deleted vectors
        std::vector<float> new_data;
        std::vector<size_t> new_ids;
        new_data.reserve((n - del_count + ins_count) * dim);
        new_ids.reserve(n - del_count + ins_count);

        for (size_t i = 0; i < n; i++) {
            if (del_set.count(i) == 0) {
                new_data.insert(new_data.end(),
                    data.data() + i * dim,
                    data.data() + (i + 1) * dim);
                new_ids.push_back(ids[i]);
            }
        }

        // Add new vectors
        inserted_ids.clear();
        inserted_base_idx.clear();
        for (size_t i = 0; i < ins_count; i++) {
            size_t base_idx = src_offset + i;
            size_t new_id = new_id_start + i;
            const float* vec = base.data.data() + base_idx * dim;
            new_data.insert(new_data.end(), vec, vec + dim);
            new_ids.push_back(new_id);
            inserted_ids.push_back(new_id);
            inserted_base_idx.push_back(base_idx);
        }

        data = std::move(new_data);
        ids = std::move(new_ids);
        n = ids.size();
    }
};

// ============================================================================
// Print degree stats
// ============================================================================
void print_degree_stats(VectorIndexAdapter* adapter) {
    auto ds = adapter->get_degree_stats();
    if (ds.total_nodes > 0) {
        std::cout << "  Degree: max=" << ds.max_degree
                  << " avg=" << std::fixed << std::setprecision(2) << ds.avg_degree
                  << " min=" << ds.min_degree
                  << " count(deg<2)=" << ds.count_low_degree
                  << " nodes=" << ds.total_nodes << "\n";
    } else {
        std::cout << "  Degree: (not available for this algorithm)\n";
    }
}

// ============================================================================
// Verify search correctness (quick sanity check)
// ============================================================================
bool verify_search(VectorIndexAdapter* adapter, const FlatVectors& base,
                   size_t dim, size_t k)
{
    std::cout << "  Verifying search correctness...\n";

    // First, print some base vector data to confirm loading is correct
    std::cout << "    base[0] first 5 values: ";
    for (size_t d = 0; d < std::min((size_t)5, dim); d++) {
        std::cout << std::fixed << std::setprecision(6) << base.row(0)[d] << " ";
    }
    std::cout << "\n";

    // Search for known vectors from the initial build
    size_t test_ids[] = {0, 100, 1000, 999999, 5000000};
    int found = 0;
    for (size_t id : test_ids) {
        Vector q(std::vector<float>(base.row(id), base.row(id) + dim));
        set_search_ef(adapter, 500);
        auto sr = adapter->search(q, k);
        
        // Check the query vector data
        if (id == 0) {
            std::cout << "    query from base[0] first 5 values: ";
            for (size_t d = 0; d < std::min((size_t)5, dim); d++) {
                std::cout << std::fixed << std::setprecision(6) << q.data()[d] << " ";
            }
            std::cout << "\n";
            
            std::cout << "    search returned " << sr.neighbors.size() << " results:\n";
            for (size_t j = 0; j < std::min((size_t)5, sr.neighbors.size()); j++) {
                std::cout << "      ID=" << sr.neighbors[j] 
                          << " dist=" << std::setprecision(6) << sr.distances[j];
                // Compute manual distance to this ID if it's in our base
                if (sr.neighbors[j] < base.n) {
                    float manual_dist = 0.0f;
                    for (size_t d = 0; d < dim; d++) {
                        float diff = q.data()[d] - base.row(sr.neighbors[j])[d];
                        manual_dist += diff * diff;
                    }
                    std::cout << " manual_L2=" << std::setprecision(6) << manual_dist;
                }
                std::cout << "\n";
            }
        }
        
        bool self_found = false;
        for (auto nid : sr.neighbors) {
            if (nid == id) { self_found = true; break; }
        }
        if (self_found) found++;
    }

    if (found >= 4) {
        std::cout << "  ✓ Search verification OK (" << found << "/5 self-matches)\n";
        return true;
    } else {
        std::cout << "  ✗ Search verification FAILED (" << found << "/5 self-matches)\n";
        
        // Additional debug: compute brute-force NN for query=base[0]
        std::cout << "    Brute-force check for base[0]:\n";
        const float* q = base.row(0);
        float best_dist = 1e30f;
        size_t best_id = 0;
        for (size_t i = 0; i < std::min((size_t)100, base.n); i++) {
            float dist = 0.0f;
            for (size_t d = 0; d < dim; d++) {
                float diff = q[d] - base.row(i)[d];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_id = i;
            }
        }
        std::cout << "    BF: best match in first 100 vectors: ID=" << best_id 
                  << " dist=" << std::setprecision(6) << best_dist << "\n";

        return false;
    }
}

// ============================================================================
// Main benchmark for one algorithm
// ============================================================================
struct CycleResult {
    size_t cycle;
    double delete_ms;
    double insert_ms;
    double qps;
    double recall;
    double memory_mb;
    size_t ef;
    DegreeStats degree;
};

void run_algorithm(const std::string& algo_name,
                   const FlatVectors& base,
                   const FlatVectors& queries,
                   const std::vector<GroundTruth>& gt_cache,
                   const std::vector<std::vector<size_t>>& del_ids_per_cycle,
                   const std::vector<std::vector<size_t>>& ins_ids_per_cycle,
                   const std::vector<std::vector<size_t>>& ins_base_idx_per_cycle,
                   const Config& cfg)
{
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "ALGORITHM: " << algo_name << "\n";
    std::cout << std::string(80, '=') << "\n";

    // Create adapter
    auto adapter = AdapterFactory::instance().create_adapter(algo_name);
    if (!adapter) {
        std::cout << "  ❌ Cannot create adapter '" << algo_name << "' - not registered in this build\n";
        return;
    }
    std::cout << "  Adapter: " << adapter->get_algorithm_name()
              << " v" << adapter->get_algorithm_version() << "\n";

    // Set parameters for 10M scale BEFORE build_index
    auto params = get_10M_params(algo_name, base.dim);
    adapter->set_parameters(params);

    // Build initial index
    std::cout << "\n  Building index with " << cfg.initial_size << " vectors...\n";
    Dataset dataset;
    for (size_t i = 0; i < cfg.initial_size; i++) {
        dataset.add_vector(Vector(std::vector<float>(base.row(i), base.row(i) + base.dim)));
        if ((i + 1) % 2000000 == 0) {
            std::cout << "    Prepared " << (i + 1) / 1000000 << "M vectors\n";
        }
    }

    auto build_t0 = std::chrono::high_resolution_clock::now();
    try {
        adapter->build_index(dataset);
    } catch (const std::exception& e) {
        std::cout << "  ❌ Build failed: " << e.what() << "\n";
        return;
    }
    auto build_t1 = std::chrono::high_resolution_clock::now();
    double build_sec = std::chrono::duration<double>(build_t1 - build_t0).count();
    std::cout << "  ✅ Built in " << std::fixed << std::setprecision(1) << build_sec << "s\n";

    // Print initial degree stats
    print_degree_stats(adapter.get());

    // Verify search works
    if (!verify_search(adapter.get(), base, base.dim, cfg.k)) {
        std::cout << "  ⚠️  Search verification failed, recall results may be unreliable\n";
    }

    // Initial recall tuning
    std::cout << "\n  Tuning for " << cfg.target_recall * 100 << "% recall...\n";
    auto init_pr = tune_for_recall(adapter.get(), queries, gt_cache[0],
                                    cfg.k, cfg.target_recall, cfg.search_threads);
    std::cout << "  ✓ Initial: ef=" << init_pr.ef << " recall=" << std::fixed
              << std::setprecision(3) << init_pr.recall
              << " QPS=" << std::setprecision(0) << init_pr.qps << "\n";

    // Store results
    std::vector<CycleResult> results;

    // Record cycle 0 (initial state)
    {
        CycleResult cr;
        cr.cycle = 0;
        cr.delete_ms = 0;
        cr.insert_ms = 0;
        cr.qps = init_pr.qps;
        cr.recall = init_pr.recall;
        cr.ef = init_pr.ef;
        cr.memory_mb = get_memory_mb();
        cr.degree = adapter->get_degree_stats();
        results.push_back(cr);
    }

    // Dynamic update cycles
    for (size_t cycle = 1; cycle <= cfg.num_cycles; cycle++) {
        std::cout << "\n  --- Cycle " << cycle << "/" << cfg.num_cycles << " ---\n";

        // Delete
        auto del_t0 = std::chrono::high_resolution_clock::now();
        const auto& del_ids = del_ids_per_cycle[cycle - 1];
        for (size_t id : del_ids) {
            adapter->delete_vector(id);
        }
        auto del_t1 = std::chrono::high_resolution_clock::now();
        double del_ms = std::chrono::duration<double, std::milli>(del_t1 - del_t0).count();
        std::cout << "  Delete " << del_ids.size() << " vectors: "
                  << std::fixed << std::setprecision(1) << del_ms << "ms\n";

        // Insert
        auto ins_t0 = std::chrono::high_resolution_clock::now();
        const auto& ins_ids = ins_ids_per_cycle[cycle - 1];
        const auto& ins_idx = ins_base_idx_per_cycle[cycle - 1];
        for (size_t i = 0; i < ins_ids.size(); i++) {
            Vector vec(std::vector<float>(base.row(ins_idx[i]), base.row(ins_idx[i]) + base.dim));
            adapter->insert_vector(vec, ins_ids[i]);
        }
        auto ins_t1 = std::chrono::high_resolution_clock::now();
        double ins_ms = std::chrono::duration<double, std::milli>(ins_t1 - ins_t0).count();
        std::cout << "  Insert " << ins_ids.size() << " vectors: "
                  << std::fixed << std::setprecision(1) << ins_ms << "ms\n";

        // Degree stats
        print_degree_stats(adapter.get());

        // Tune recall for this cycle
        std::cout << "  Tuning recall...\n";
        auto pr = tune_for_recall(adapter.get(), queries, gt_cache[cycle],
                                   cfg.k, cfg.target_recall, cfg.search_threads);
        std::cout << "  Recall=" << std::fixed << std::setprecision(3) << pr.recall
                  << " @ ef=" << pr.ef << " QPS=" << std::setprecision(0) << pr.qps << "\n";

        CycleResult cr;
        cr.cycle = cycle;
        cr.delete_ms = del_ms;
        cr.insert_ms = ins_ms;
        cr.qps = pr.qps;
        cr.recall = pr.recall;
        cr.ef = pr.ef;
        cr.memory_mb = get_memory_mb();
        cr.degree = adapter->get_degree_stats();
        results.push_back(cr);
    }

    // Print summary table
    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "SUMMARY: " << adapter->get_algorithm_name() << " on DEEP10M\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << "Build time: " << std::fixed << std::setprecision(1) << build_sec << "s\n\n";

    std::cout << std::setw(6) << "Cycle" << " | "
              << std::setw(10) << "Del(ms)" << " | "
              << std::setw(12) << "Ins(ms)" << " | "
              << std::setw(8) << "QPS" << " | "
              << std::setw(10) << "Recall@10" << " | "
              << std::setw(5) << "ef" << " | "
              << std::setw(10) << "Mem(MB)" << " | "
              << std::setw(6) << "MaxDeg" << " | "
              << std::setw(8) << "AvgDeg" << " | "
              << std::setw(6) << "MinDeg" << " | "
              << std::setw(7) << "Deg<2" << "\n";
    std::cout << std::string(120, '-') << "\n";

    for (const auto& cr : results) {
        std::cout << std::setw(6) << cr.cycle << " | "
                  << std::setw(10) << std::fixed << std::setprecision(1) << cr.delete_ms << " | "
                  << std::setw(12) << std::setprecision(1) << cr.insert_ms << " | "
                  << std::setw(8) << std::setprecision(0) << cr.qps << " | "
                  << std::setw(10) << std::setprecision(3) << cr.recall << " | "
                  << std::setw(5) << cr.ef << " | "
                  << std::setw(10) << std::setprecision(1) << cr.memory_mb << " | "
                  << std::setw(6) << cr.degree.max_degree << " | "
                  << std::setw(8) << std::setprecision(2) << cr.degree.avg_degree << " | "
                  << std::setw(6) << cr.degree.min_degree << " | "
                  << std::setw(7) << cr.degree.count_low_degree << "\n";
    }
    std::cout << "\n";
}

// ============================================================================
// Main
// ============================================================================
int main(int argc, char* argv[]) {
    Config cfg;

    // Parse arguments
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--algorithm" && i + 1 < argc) {
            std::string alg = argv[++i];
            // Support comma-separated list
            size_t pos = 0;
            while ((pos = alg.find(',')) != std::string::npos) {
                cfg.algorithms.push_back(alg.substr(0, pos));
                alg.erase(0, pos + 1);
            }
            cfg.algorithms.push_back(alg);
        } else if (arg == "--all") {
            // All non-conflicting algorithms in current build
            cfg.algorithms = {"hnsw", "wolverine", "mnru",
                              "cleann", "diskann", "greator", "ipdiskann", "lmdiskann"};
        } else if (arg == "--cycles" && i + 1 < argc) {
            cfg.num_cycles = std::stoul(argv[++i]);
        } else if (arg == "--queries" && i + 1 < argc) {
            cfg.num_queries = std::stoul(argv[++i]);
        } else if (arg == "--clear-gt-cache") {
            // Will be handled after config is set
            system(("rm -rf " + cfg.gt_cache_dir + "/*").c_str());
            std::cout << "Cleared GT cache\n";
        } else if (arg == "--help") {
            std::cout << "DEEP10M Dynamic Benchmark\n"
                      << "Usage: " << argv[0] << " [options]\n"
                      << "  --algorithm <name[,name2,...]>  Algorithms to test\n"
                      << "  --all                           Test all available algorithms\n"
                      << "  --cycles <n>                    Number of update cycles (default: 5)\n"
                      << "  --queries <n>                   Number of queries (default: 1000)\n"
                      << "  --clear-gt-cache                Clear cached ground truth\n"
                      << "  --help                          Show this help\n";
            return 0;
        }
    }

    if (cfg.algorithms.empty()) {
        cfg.algorithms = {"hnsw", "wolverine", "mnru",
                          "cleann", "diskann", "greator", "ipdiskann", "lmdiskann"};
    }

    // Print config
    std::cout << std::string(80, '=') << "\n";
    std::cout << "DEEP10M DYNAMIC BENCHMARK\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << "Initial size: " << cfg.initial_size << " (10M)\n";
    std::cout << "Update size:  " << cfg.update_size << " per cycle (10%)\n";
    std::cout << "Cycles:       " << cfg.num_cycles << "\n";
    std::cout << "Queries:      " << cfg.num_queries << "\n";
    std::cout << "Target recall: " << cfg.target_recall << "\n";
    std::cout << "Algorithms:   ";
    for (const auto& a : cfg.algorithms) std::cout << a << " ";
    std::cout << "\n";
    std::cout << "Search threads: " << cfg.search_threads << "\n";
    std::cout << "GT threads:     " << cfg.gt_threads << "\n";
    std::cout << std::string(80, '=') << "\n\n";

    // ========================================================================
    // Step 1: Load data
    // ========================================================================
    size_t total_vectors = cfg.initial_size + cfg.num_cycles * cfg.update_size;
    std::cout << "📂 Loading " << total_vectors << " base vectors...\n";
    auto base = load_fbin(cfg.base_path, total_vectors);

    std::cout << "\n📂 Loading queries...\n";
    auto queries = load_fbin(cfg.query_path, cfg.num_queries);
    if (queries.n > cfg.num_queries) {
        queries.n = cfg.num_queries;
        queries.data.resize(queries.n * queries.dim);
    }

    // ========================================================================
    // Step 2: Precompute active sets and GT for each cycle state
    // ========================================================================
    std::cout << "\n📊 Precomputing active vector sets and ground truth for all " 
              << (cfg.num_cycles + 1) << " states...\n";

    // Create GT cache directory
    system(("mkdir -p " + cfg.gt_cache_dir).c_str());

    // Track cycle states: which vectors are deleted/inserted
    ActiveSet active;
    active.init(base, cfg.initial_size);

    std::vector<GroundTruth> gt_cache(cfg.num_cycles + 1);
    std::vector<std::vector<size_t>> del_ids_per_cycle(cfg.num_cycles);
    std::vector<std::vector<size_t>> ins_ids_per_cycle(cfg.num_cycles);
    std::vector<std::vector<size_t>> ins_base_idx_per_cycle(cfg.num_cycles);

    size_t next_new_id = cfg.initial_size;
    size_t next_base_offset = cfg.initial_size;

    for (size_t c = 0; c <= cfg.num_cycles; c++) {
        std::string gt_file = cfg.gt_cache_dir + "/gt_cycle_" + std::to_string(c)
                            + "_q" + std::to_string(cfg.num_queries)
                            + "_k" + std::to_string(cfg.k) + ".bin";

        if (gt_cache_exists(gt_file)) {
            std::cout << "  Cycle " << c << ": Loading cached GT from " << gt_file << "\n";
            gt_cache[c] = load_gt(gt_file);
        } else {
            std::cout << "  Cycle " << c << ": Computing GT (active=" << active.n << " vectors)\n";
            gt_cache[c] = compute_groundtruth(
                queries.data.data(), queries.n, queries.dim,
                active.data.data(), active.ids.data(), active.n,
                cfg.k, cfg.gt_threads);
            save_gt(gt_cache[c], gt_file);
            std::cout << "    Saved to " << gt_file << "\n";
        }

        // Advance to next cycle state (except after last cycle)
        if (c < cfg.num_cycles) {
            std::vector<size_t> del_ids, ins_ids, ins_idx;
            active.update_cycle(base, next_base_offset,
                                cfg.update_size, cfg.update_size,
                                next_new_id, del_ids, ins_ids, ins_idx);
            del_ids_per_cycle[c] = del_ids;
            ins_ids_per_cycle[c] = ins_ids;
            ins_base_idx_per_cycle[c] = ins_idx;
            next_new_id += cfg.update_size;
            next_base_offset += cfg.update_size;
        }
    }

    std::cout << "\n✅ All GT precomputed. Memory: " << std::fixed << std::setprecision(0)
              << get_memory_mb() << " MB\n";

    // ========================================================================
    // Step 3: Run each algorithm
    // ========================================================================
    for (const auto& algo : cfg.algorithms) {
        run_algorithm(algo, base, queries, gt_cache,
                      del_ids_per_cycle, ins_ids_per_cycle, ins_base_idx_per_cycle,
                      cfg);
    }

    std::cout << "\n" << std::string(80, '=') << "\n";
    std::cout << "✅ All benchmarks completed!\n";
    std::cout << std::string(80, '=') << "\n";

    return 0;
}
