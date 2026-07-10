#pragma once

#include <vector>
#include <string>
#include <memory>

/**
 * Simplified Wolverine interface for testing
 * This is a placeholder implementation
 */
namespace wolverine {

// Distance metric types
enum class MetricType {
    L2,           // Euclidean distance
    IP            // Inner Product (MIPS)
};

// Degree statistics
struct DegreeStats {
    size_t max_degree = 0;
    double avg_degree = 0.0;
    size_t min_degree = 0;
    size_t count_low_degree = 0;  // count of nodes with degree < 2
    size_t total_nodes = 0;
};

class Index {
public:
    Index() = default;
    virtual ~Index() = default;
    
    // Build index from vectors
    virtual void build(const std::vector<std::vector<float>>& data) = 0;
    
    // Insert a new vector
    virtual void insert(const std::vector<float>& vector, size_t id) = 0;
    
    // Update an existing vector
    virtual void update(const std::vector<float>& vector, size_t id) = 0;
    
    // Delete a vector
    virtual void remove(size_t id) = 0;
    
    // Batch delete vectors (optional, for better performance)
    virtual void batch_remove(const std::vector<size_t>& ids) {
        for (size_t id : ids) {
            remove(id);
        }
    }
    
    // Search for k nearest neighbors
    virtual std::vector<size_t> search(const std::vector<float>& query, size_t k) = 0;
    
    // Get current index size
    virtual size_t size() const = 0;
    
    // Get degree statistics
    virtual DegreeStats get_degree_stats() const { return DegreeStats{}; }
    
    // Set ef_search parameter
    virtual void set_ef(size_t ef) { (void)ef; }
};

// Factory method to create index with optional metric type
std::unique_ptr<Index> create_index(const std::string& config_path = "", MetricType metric = MetricType::L2);

} // namespace wolverine