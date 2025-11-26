#include <iostream>
#include <vector>
#include "algorithms/mnru/include/mint.hpp"

int main() {
    try {
        std::cout << "Creating MINT index..." << std::endl;
        auto index = mnru::create_mint_index(128);
        std::cout << "Index created successfully!" << std::endl;
        
        std::cout << "Inserting a vector..." << std::endl;
        std::vector<float> vec(128, 1.0f);
        index->insert(vec, 0);
        std::cout << "Vector inserted successfully!" << std::endl;
        
        std::cout << "Index size: " << index->size() << std::endl;
        
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
