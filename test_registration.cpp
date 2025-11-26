#include "include/vector_index_adapter.hpp"
#include "adapters/wolverine/wolverine_adapter.hpp"
#include "adapters/mnru/mnru_adapter.hpp"
#include <iostream>

using namespace vub;

int main() {
    std::cout << "Testing adapter registration...\n";
    
    auto available_algos = AdapterFactory::instance().get_available_algorithms();
    std::cout << "Available algorithms: " << available_algos.size() << "\n";
    
    for (const auto& algo : available_algos) {
        std::cout << "  - " << algo << "\n";
    }
    
    return 0;
}