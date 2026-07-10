#include "wolverine.h"
#include <stdexcept>
#include <random>
#include <algorithm>
#include <unordered_set>
#include <unordered_map>
#include <queue>
#include <cmath>
#include <memory>
#include <set>
#include <iostream>

// Include the real Wolverine HNSW implementation
#include "../hnsw_Wolverine/hnswlib.h"
#include "../hnsw_Wolverine/space_l2.h"
#include "../hnsw_Wolverine/space_ip.h"

namespace wolverine {

// Real Wolverine implementation using the authentic HNSW with APPROXIMATE_TWOHOP_DELETE
class RealWolverine : public Index {
private:
    std::unique_ptr<hnswlib::SpaceInterface<float>> space_;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw_index_;
    size_t dimension_;
    size_t max_elements_;
    size_t current_count_ = 0;
    MetricType metric_type_;
    
    // Wolverine-specific parameters
    // Wolverine delete model constants
    // Models: 0=VIOLENT_DELETE, 1=PINTOPOUT_DELETE, 2=SEARCH_DELETE, 
    //         3=TWOHOP_DELETE, 4=APPROXIMATE_TWOHOP_DELETE, 5=REFACTOR_DELETE
    // Original Wolverine uses model=0 (VIOLENT_DELETE) by default
    static constexpr int WOLVERINE_DELETE_MODEL = 0; // VIOLENT_DELETE (original default)
    static constexpr int NEW_LINK_SIZE = 16;  // Same as M

public:
    RealWolverine(MetricType metric = MetricType::L2) 
        : dimension_(0), max_elements_(0), metric_type_(metric) {}
    
    void build(const std::vector<std::vector<float>>& data) override {
        if (data.empty()) return;
        
        dimension_ = data[0].size();
        max_elements_ = data.size() * 2; // Allow for future insertions
        
        // Initialize space based on metric type
        if (metric_type_ == MetricType::IP) {
            space_ = std::make_unique<hnswlib::InnerProductSpace>(dimension_);
            std::cout << "Wolverine: Using Inner Product (MIPS) distance" << std::endl;
        } else {
            space_ = std::make_unique<hnswlib::L2Space>(dimension_);
            std::cout << "Wolverine: Using L2 distance" << std::endl;
        }
        
        // Create Wolverine HNSW index with optimized parameters
        hnsw_index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
            space_.get(),
            max_elements_,
            16,  // M - connections per layer
            200  // ef_construction - search width during construction
        );
        
        // Add all data points to build the index
        for (size_t i = 0; i < data.size(); ++i) {
            hnsw_index_->addPoint(data[i].data(), i);
        }
        
        current_count_ = data.size();
    }
    
    void insert(const std::vector<float>& vector, size_t id) override {
        if (dimension_ == 0) {
            dimension_ = vector.size();
            max_elements_ = 10000; // Default capacity
            if (metric_type_ == MetricType::IP) {
                space_ = std::make_unique<hnswlib::InnerProductSpace>(dimension_);
            } else {
                space_ = std::make_unique<hnswlib::L2Space>(dimension_);
            }
            hnsw_index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
                space_.get(), max_elements_, 16, 200
            );
        }
        
        if (vector.size() != dimension_) {
            throw std::runtime_error("Vector dimension mismatch");
        }
        
        hnsw_index_->addPoint(vector.data(), id);
        current_count_++;
    }
    
    void update(const std::vector<float>& vector, size_t id) override {
        // Wolverine approach: delete then re-insert with advanced repair
        if (vector.size() != dimension_) {
            throw std::runtime_error("Vector dimension mismatch");
        }
        
        // For high-dimensional data, use simple markDelete
        if (dimension_ > 500) {
            hnsw_index_->markDelete(id);
        } else {
            // First remove the old point using Wolverine's patch delete
            std::vector<hnswlib::labeltype> delete_list = {id};
            hnsw_index_->patchDelete(delete_list, WOLVERINE_DELETE_MODEL, NEW_LINK_SIZE, 1);
        }
        
        // Then re-insert with new data
        hnsw_index_->addPoint(vector.data(), id);
    }
    
    void remove(size_t id) override {
        // For high-dimensional data (>500D), use simple markDelete
        // patchDelete can crash on high-dim due to memory/stack issues
        if (dimension_ > 500) {
            hnsw_index_->markDelete(id);
        } else {
            // Use Wolverine's advanced patch delete algorithm for graph repair
            std::vector<hnswlib::labeltype> delete_list = {id};
            hnsw_index_->patchDelete(delete_list, WOLVERINE_DELETE_MODEL, NEW_LINK_SIZE, 1);
        }
        current_count_--;
    }
    
    // Batch delete for better performance
    void batch_remove(const std::vector<size_t>& ids) override {
        if (ids.empty()) return;
        
        std::cerr << "[DEBUG] batch_remove: ids.size()=" << ids.size() 
                  << ", dimension_=" << dimension_ << std::endl;
        
        // For high-dimensional data (>500D), use simple markDelete
        // patchDelete can have issues on high-dim data
        if (dimension_ > 500) {
            std::cerr << "[DEBUG] batch_remove: using markDelete for high-dim data" << std::endl;
            for (size_t id : ids) {
                hnsw_index_->markDelete(id);
            }
            current_count_ -= ids.size();
            return;
        }
        
        std::cerr << "[DEBUG] batch_remove: preparing delete_list..." << std::endl;
        
        // Use Wolverine's patchDelete with VIOLENT_DELETE (model=0) for better stability
        // Process all IDs in a single batch call for efficiency
        std::vector<hnswlib::labeltype> delete_list;
        delete_list.reserve(ids.size());
        for (size_t id : ids) {
            delete_list.push_back(static_cast<hnswlib::labeltype>(id));
        }
        
        std::cerr << "[DEBUG] batch_remove: delete_list.size()=" << delete_list.size() 
                  << ", first id=" << delete_list[0] 
                  << ", last id=" << delete_list.back() << std::endl;
        std::cerr << "[DEBUG] batch_remove: cur_element_count=" << hnsw_index_->cur_element_count << std::endl;
        std::cerr << "[DEBUG] batch_remove: calling patchDelete (model=" << WOLVERINE_DELETE_MODEL 
                  << ", newLinkSize=" << NEW_LINK_SIZE << ")..." << std::endl;
        
        hnsw_index_->patchDelete(delete_list, WOLVERINE_DELETE_MODEL, NEW_LINK_SIZE, 1);
        
        std::cerr << "[DEBUG] batch_remove: patchDelete done" << std::endl;
        current_count_ -= ids.size();
    }
    
    std::vector<size_t> search(const std::vector<float>& query, size_t k) override {
        if (query.size() != dimension_) {
            throw std::runtime_error("Query dimension mismatch");
        }
        if (!hnsw_index_ || current_count_ == 0) {
            return {};
        }
        
        auto result = hnsw_index_->searchKnn(query.data(), k);
        
        std::vector<size_t> results;
        results.reserve(result.size());
        while (!result.empty()) {
            results.push_back(result.top().second);
            result.pop();
        }
        
        // Results are in reverse order, so reverse them
        std::reverse(results.begin(), results.end());
        return results;
    }
    
    size_t size() const override {
        return current_count_;
    }
    
    DegreeStats get_degree_stats() const override {
        DegreeStats stats;
        if (!hnsw_index_) return stats;
        
        size_t count = hnsw_index_->cur_element_count;
        if (count == 0) return stats;
        
        stats.total_nodes = count;
        stats.max_degree = 0;
        stats.min_degree = SIZE_MAX;
        size_t total_degree = 0;
        stats.count_low_degree = 0;
        
        for (size_t i = 0; i < count; i++) {
            // Get link list at level 0
            auto* ll = hnsw_index_->get_linklist0(i);
            size_t degree = hnsw_index_->getListCount(ll);
            
            total_degree += degree;
            if (degree > stats.max_degree) stats.max_degree = degree;
            if (degree < stats.min_degree) stats.min_degree = degree;
            if (degree < 2) stats.count_low_degree++;
        }
        
        stats.avg_degree = static_cast<double>(total_degree) / count;
        return stats;
    }
    
    void set_ef(size_t ef) override {
        ef_search_ = ef;
        if (hnsw_index_) {
            hnsw_index_->setEf(ef);
        }
    }

private:
    size_t ef_search_ = 50;
};

std::unique_ptr<Index> create_index(const std::string& config_path, MetricType metric) {
    return std::make_unique<RealWolverine>(metric);
}

} // namespace wolverine