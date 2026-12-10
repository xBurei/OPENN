#pragma once

#include "../matrix/matrix.hpp"

class kernel : public matrix
{
    private:
        uint8_t stride_;
        uint8_t size_;

        matrix  scalars_;

    public:
        kernel(void) : matrix(), stride_(), size_()
        { }

        kernel(float *memory, uint8_t k_size, uint8_t stride) :
        matrix(memory, k_size, k_size), size_(k_size), stride_(stride)
        {

        }

        void    convolve(matrix& X, size_t col, size_t row, matrix& Z)
        {
            
        }
};