#pragma once

#include "../matrix/matrix.hpp"
#include <cstring>

/*  Each convolutional layer owns a set of kernels sliding on input data    */
class convolutional
{
    private:
        matrix  k_;     //kernels
        matrix  b_;     //biases

        matrix  dK;
        matrix  dB;

        /*  For now we only support single channel input/output
            iirc we would need to update matrices class to have 3+ axis tensors, or use Eigen
        */

        uint8_t k_count_;   //kernel related data : necessary for convolution
        uint8_t k_size_;
        uint8_t stride_;
        uint8_t padding_;

    public:
        //Defaults to Lenet-5 kernels
        convolutional(void) : k_size_(5), stride_(1), padding_(0)
        { }

        convolutional(uint8_t k, uint8_t s, uint8_t p) :
        k_size_(k), stride_(s), padding_(p)
        { }

        /* Performs convolution using Frobenius inner product : https://en.wikipedia.org/wiki/Frobenius_inner_product
        conceptually, sum all elements of hadamrd product between input and kernel 
        */

        //This version does not account for padding yet
        void    forward(const matrix &X, matrix &Z)
        {
            for (size_t r = 0; r < X.get_row(); r += stride_)
            {
                for (size_t c = 0; c < X.get_col(); c += stride_)
                {
                    float   patch[k_size_ * k_size_] = { 0.f };
                    
                    for (uint8_t i = 0; i < k_size_ * k_size_; i++)
                    {
                        if (r - padding_ < 0 || c - padding_ < 0 ||
                            r + padding_ > X.get_row() || c + padding_ > X.get_col())
                            patch[i] = 0.0f;
                        else
                            patch[i] = X.at(r, c);
                    }
                }
            }
        }

        void    backward()
        {

        }

        void    update(float lr)
        {

        }

        //getters


};

