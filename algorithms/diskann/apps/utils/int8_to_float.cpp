// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include <iostream>
#include "utils.h"

int main(int argc, char **argv)
{
    if (argc != 3)
    {
        std::cout << argv[0] << " input_double_bin output_float_bin" << std::endl;
        exit(-1);
    }

    double *input;
    size_t npts, nd;
    diskann::load_bin<double>(argv[1], input, npts, nd);
    float *output = new float[npts * nd];
    
    for (size_t i = 0; i < npts * nd; i++) {
        output[i] = static_cast<float>(input[i]);
    }
    
    diskann::save_bin<float>(argv[2], output, npts, nd);
    delete[] output;
    delete[] input;
}