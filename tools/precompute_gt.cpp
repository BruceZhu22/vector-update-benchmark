// precompute_gt.cpp — algorithm-independent GT cache for update_benchmark modes.
// Safe to run alongside a serial-insert experiment (uses OpenMP for GT only).
// Cache format/labels must match tools/update_benchmark.cpp.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <string>
#include <sys/stat.h>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct FlatMatrix {
    size_t n = 0, dim = 0;
    std::vector<float> data;
    float* row(size_t i) { return data.data() + i * dim; }
    const float* row(size_t i) const { return data.data() + i * dim; }
};

static bool file_exists(const std::string& path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

static void ensure_dir(const std::string& dir) {
    if (!dir.empty()) mkdir(dir.c_str(), 0755);
}

static FlatMatrix load_fbin_range(const std::string& path, size_t offset, size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    int32_t n = 0, d = 0;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&d), 4);
    if (n <= 0 || d <= 0) throw std::runtime_error("Bad fbin header: " + path);
    if (offset + count > (size_t)n)
        throw std::runtime_error("range [" + std::to_string(offset) + "," +
                                 std::to_string(offset + count) + ") exceeds n=" +
                                 std::to_string(n));
    std::streamoff seek = 8 + static_cast<std::streamoff>(offset) *
                          static_cast<std::streamoff>(d) * sizeof(float);
    f.seekg(seek, std::ios::beg);
    FlatMatrix m;
    m.n = count;
    m.dim = (size_t)d;
    m.data.resize(count * (size_t)d);
    f.read(reinterpret_cast<char*>(m.data.data()),
           static_cast<std::streamsize>(count * (size_t)d * sizeof(float)));
    if (!f) throw std::runtime_error("short read: " + path);
    return m;
}

static FlatMatrix load_fbin_prefix(const std::string& path, size_t count) {
    return load_fbin_range(path, 0, count);
}

static void save_gt(const std::string& path,
                    const std::vector<std::vector<size_t>>& gt) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    uint64_t Q = gt.size();
    uint64_t K = Q > 0 ? gt[0].size() : 0;
    f.write(reinterpret_cast<const char*>(&Q), 8);
    f.write(reinterpret_cast<const char*>(&K), 8);
    for (size_t q = 0; q < Q; ++q)
        f.write(reinterpret_cast<const char*>(gt[q].data()), K * sizeof(size_t));
}

static std::vector<std::vector<size_t>>
compute_gt_active(const FlatMatrix& all, const std::vector<char>& active,
                  const FlatMatrix& queries, size_t k, int threads) {
    size_t Q = queries.n;
    size_t N = all.n;
    size_t dim = all.dim;
    std::vector<std::vector<size_t>> gt(Q);

    // Collect active ids once
    std::vector<size_t> aids;
    aids.reserve(N);
    for (size_t i = 0; i < N; ++i) if (active[i]) aids.push_back(i);

#pragma omp parallel for num_threads(threads) schedule(dynamic, 4)
    for (size_t q = 0; q < Q; ++q) {
        const float* qp = queries.row(q);
        std::priority_queue<std::pair<float, size_t>> heap;
        for (size_t id : aids) {
            const float* vp = all.row(id);
            float dist = 0.f;
            for (size_t d = 0; d < dim; ++d) {
                float diff = qp[d] - vp[d];
                dist += diff * diff;
            }
            if (heap.size() < k) heap.push({dist, id});
            else if (dist < heap.top().first) {
                heap.pop();
                heap.push({dist, id});
            }
        }
        gt[q].resize(heap.size());
        size_t idx = heap.size();
        while (!heap.empty()) {
            gt[q][--idx] = heap.top().second;
            heap.pop();
        }
    }
    return gt;
}

// Fresh sequential IDs over current active set (for from-scratch comparison)
static std::vector<std::vector<size_t>>
compute_gt_fresh(const FlatMatrix& all, const std::vector<size_t>& active_ids,
                 const FlatMatrix& queries, size_t k, int threads) {
    size_t Q = queries.n;
    size_t N = active_ids.size();
    size_t dim = all.dim;
    std::vector<std::vector<size_t>> gt(Q);

#pragma omp parallel for num_threads(threads) schedule(dynamic, 4)
    for (size_t q = 0; q < Q; ++q) {
        const float* qp = queries.row(q);
        std::priority_queue<std::pair<float, size_t>> heap;
        for (size_t fi = 0; fi < N; ++fi) {
            const float* vp = all.row(active_ids[fi]);
            float dist = 0.f;
            for (size_t d = 0; d < dim; ++d) {
                float diff = qp[d] - vp[d];
                dist += diff * diff;
            }
            if (heap.size() < k) heap.push({dist, fi});
            else if (dist < heap.top().first) {
                heap.pop();
                heap.push({dist, fi});
            }
        }
        gt[q].resize(heap.size());
        size_t idx = heap.size();
        while (!heap.empty()) {
            gt[q][--idx] = heap.top().second;
            heap.pop();
        }
    }
    return gt;
}

static void maybe_compute(const std::string& gt_dir, const std::string& label,
                          const FlatMatrix& all, const std::vector<char>& active,
                          const FlatMatrix& queries, size_t k, int threads,
                          bool fresh) {
    std::string path = gt_dir + "/gt_" + label + ".bin";
    if (file_exists(path)) {
        std::cout << "  [skip] " << path << " exists\n";
        return;
    }
    size_t n_active = 0;
    for (char a : active) if (a) ++n_active;
    std::cout << "  Computing " << label << " (active=" << n_active << ")... "
              << std::flush;
    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<std::vector<size_t>> gt;
    if (fresh) {
        std::vector<size_t> aids;
        aids.reserve(n_active);
        for (size_t i = 0; i < active.size(); ++i) if (active[i]) aids.push_back(i);
        gt = compute_gt_fresh(all, aids, queries, k, threads);
    } else {
        gt = compute_gt_active(all, active, queries, k, threads);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    save_gt(path, gt);
    std::cout << "done in " << std::fixed << sec << "s → " << path << "\n";
}

static void precompute_insert(FlatMatrix& all, FlatMatrix& queries,
                              size_t base_n, size_t update_n, size_t epochs,
                              size_t k, int threads, const std::string& gt_dir) {
    std::cout << "\n=== INSERT GT (base=" << base_n << " + insert=" << update_n << ") ===\n";
    std::vector<char> active(all.n, 0);
    for (size_t i = 0; i < base_n; ++i) active[i] = 1;
    maybe_compute(gt_dir, "insert_initial", all, active, queries, k, threads, false);

    size_t ops = update_n / epochs;
    for (size_t ep = 0; ep < epochs; ++ep) {
        size_t start = base_n + ep * ops;
        size_t end = (ep + 1 == epochs) ? base_n + update_n : base_n + (ep + 1) * ops;
        for (size_t id = start; id < end; ++id) active[id] = 1;
        maybe_compute(gt_dir, "insert_epoch" + std::to_string(ep + 1),
                      all, active, queries, k, threads, false);
    }
    maybe_compute(gt_dir, "insert_scratch", all, active, queries, k, threads, true);
}

static void precompute_delete(FlatMatrix& all, FlatMatrix& queries,
                              size_t base_n, size_t update_n, size_t epochs,
                              size_t k, int threads, const std::string& gt_dir) {
    std::cout << "\n=== DELETE GT (start=" << (base_n + update_n)
              << " → end=" << base_n << ") ===\n";
    std::vector<char> active(all.n, 1);
    maybe_compute(gt_dir, "delete_initial", all, active, queries, k, threads, false);

    size_t ops = update_n / epochs;
    for (size_t ep = 0; ep < epochs; ++ep) {
        size_t start = base_n + ep * ops;
        size_t end = (ep + 1 == epochs) ? base_n + update_n : base_n + (ep + 1) * ops;
        for (size_t id = start; id < end; ++id) active[id] = 0;
        maybe_compute(gt_dir, "delete_epoch" + std::to_string(ep + 1),
                      all, active, queries, k, threads, false);
    }
    maybe_compute(gt_dir, "delete_scratch", all, active, queries, k, threads, true);
}

static void precompute_mixed(FlatMatrix& all, FlatMatrix& queries,
                             size_t base_n, size_t delete_per_epoch,
                             size_t insert_per_epoch, size_t epochs,
                             size_t k, int threads, const std::string& gt_dir) {
    std::cout << "\n=== MIXED GT (base=" << base_n << ", D=" << delete_per_epoch
              << ", I=" << insert_per_epoch << ", epochs=" << epochs << ") ===\n";
    size_t total_inserts = insert_per_epoch * epochs;
    if (base_n + total_inserts > all.n)
        throw std::runtime_error("mixed needs base+inserts vectors in pool");

    std::vector<char> active(all.n, 0);
    for (size_t i = 0; i < base_n; ++i) active[i] = 1;
    maybe_compute(gt_dir, "mixed_initial", all, active, queries, k, threads, false);

    size_t window_front = 0;
    size_t next_insert = base_n;
    for (size_t ep = 0; ep < epochs; ++ep) {
        for (size_t i = 0; i < delete_per_epoch; ++i)
            active[window_front + i] = 0;
        window_front += delete_per_epoch;
        for (size_t i = 0; i < insert_per_epoch; ++i)
            active[next_insert + i] = 1;
        next_insert += insert_per_epoch;
        maybe_compute(gt_dir, "mixed_epoch" + std::to_string(ep + 1),
                      all, active, queries, k, threads, false);
    }
    maybe_compute(gt_dir, "mixed_scratch", all, active, queries, k, threads, true);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);

    std::string mode = "delete,mixed";  // insert already cached for LAION run
    std::string base_path, query_path, update_path, gt_dir;
    size_t base_n = 10000000;
    size_t update_n = 10000000;
    size_t update_offset = 10000000;
    size_t epochs = 5;
    size_t queries_n = 1000;
    size_t k = 10;
    int threads = 80;
    size_t delete_per_epoch = 0;
    size_t insert_per_epoch = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](size_t& v) { if (i + 1 < argc) v = std::stoull(argv[++i]); };
        auto nexts = [&](std::string& v) { if (i + 1 < argc) v = argv[++i]; };
        if (a == "--mode") nexts(mode);
        else if (a == "--base-path") nexts(base_path);
        else if (a == "--query-path") nexts(query_path);
        else if (a == "--update-path") nexts(update_path);
        else if (a == "--gt-dir") nexts(gt_dir);
        else if (a == "--base-size") next(base_n);
        else if (a == "--update-size") next(update_n);
        else if (a == "--update-offset") next(update_offset);
        else if (a == "--epochs") next(epochs);
        else if (a == "--queries") next(queries_n);
        else if (a == "--k") next(k);
        else if (a == "--threads") {
            size_t t = 0; next(t); threads = (int)t;
        }
        else if (a == "--delete-per-epoch") next(delete_per_epoch);
        else if (a == "--insert-per-epoch") next(insert_per_epoch);
        else if (a == "--help") {
            std::cout << "Usage: precompute_gt --base-path ... --query-path ... "
                         "--update-path ... --gt-dir ... [options]\n"
                      << "  --mode insert|delete|mixed|comma-list  (default: delete,mixed)\n"
                      << "  --threads N   OpenMP threads (default 80; leave cores for insert)\n";
            return 0;
        }
    }

    if (base_path.empty() || query_path.empty() || gt_dir.empty()) {
        std::cerr << "Need --base-path --query-path --gt-dir\n";
        return 1;
    }
    if (update_path.empty()) update_path = base_path;
    if (delete_per_epoch == 0) delete_per_epoch = update_n / epochs;
    if (insert_per_epoch == 0) insert_per_epoch = update_n / epochs;

    ensure_dir(gt_dir);

    std::cout << "precompute_gt\n"
              << "  mode=" << mode << " threads=" << threads << "\n"
              << "  base_n=" << base_n << " update_n=" << update_n
              << " offset=" << update_offset << " epochs=" << epochs << "\n"
              << "  gt_dir=" << gt_dir << "\n";

#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif

    // Load [0, base_n) + [offset, offset+update_n) into contiguous all[0..base+update)
    // For mixed with I*epochs == update_n, same pool works.
    size_t pool = base_n + update_n;
    // mixed may need base + insert_per_epoch*epochs; default equals update_n
    size_t mixed_need = base_n + insert_per_epoch * epochs;
    if (mixed_need > pool) pool = mixed_need;

    std::cout << "Loading pool of " << pool << " vectors...\n";
    FlatMatrix all;
    all.n = pool;
    {
        auto base = load_fbin_prefix(base_path, base_n);
        all.dim = base.dim;
        all.data.resize(pool * all.dim);
        std::memcpy(all.data.data(), base.data.data(),
                    base_n * all.dim * sizeof(float));
        // held-out inserts
        size_t need_upd = pool - base_n;
        auto upd = load_fbin_range(update_path, update_offset, need_upd);
        if (upd.dim != all.dim) throw std::runtime_error("dim mismatch");
        std::memcpy(all.data.data() + base_n * all.dim, upd.data.data(),
                    need_upd * all.dim * sizeof(float));
    }
    std::cout << "  pool loaded dim=" << all.dim << "\n";

    auto queries = load_fbin_prefix(query_path, queries_n);
    if (queries.dim != all.dim) throw std::runtime_error("query dim mismatch");
    std::cout << "  queries=" << queries.n << "\n";

    auto has = [&](const char* name) {
        return mode.find(name) != std::string::npos;
    };

    try {
        if (has("insert"))
            precompute_insert(all, queries, base_n, update_n, epochs, k, threads, gt_dir);
        if (has("delete"))
            precompute_delete(all, queries, base_n, update_n, epochs, k, threads, gt_dir);
        if (has("mixed"))
            precompute_mixed(all, queries, base_n, delete_per_epoch, insert_per_epoch,
                             epochs, k, threads, gt_dir);
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }

    std::cout << "\nAll requested GT caches ready in " << gt_dir << "\n";
    return 0;
}
