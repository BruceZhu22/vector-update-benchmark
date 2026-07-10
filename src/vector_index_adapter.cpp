#include "vector_index_adapter.hpp"

namespace vub {

// Vector implementation
Vector::Vector(const std::vector<float>& data) : data_(data) {}
Vector::Vector(std::vector<float>&& data) : data_(std::move(data)) {}

const std::vector<float>& Vector::data() const { return data_; }
std::vector<float>& Vector::data() { return data_; }
size_t Vector::dimension() const { return data_.size(); }

const float* Vector::raw_data() const { return data_.data(); }
float* Vector::raw_data() { return data_.data(); }

// Dataset implementation  
Dataset::Dataset(const std::string& filename) {
    // TODO: Implement file loading
}

void Dataset::load_from_file(const std::string& filename) {
    // TODO: Implement file loading
}

void Dataset::save_to_file(const std::string& filename) const {
    // TODO: Implement file saving  
}

// AdapterFactory implementation
AdapterFactory& AdapterFactory::instance() {
    static AdapterFactory factory;
    return factory;
}

void AdapterFactory::register_adapter(const std::string& name, CreateFunction create_func) {
    creators_[name] = create_func;
}

std::unique_ptr<VectorIndexAdapter> AdapterFactory::create_adapter(const std::string& name) {
    auto it = creators_.find(name);
    if (it != creators_.end()) {
        return it->second();
    }
    return nullptr;
}

std::vector<std::string> AdapterFactory::get_available_algorithms() const {
    std::vector<std::string> algorithms;
    for (const auto& pair : creators_) {
        algorithms.push_back(pair.first);
    }
    return algorithms;
}

} // namespace vub
