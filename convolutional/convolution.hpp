#pragma once

#include "../matrix/matrix.hpp"

class convolutional
{
    private:
        matrix  weights_;
        matrix  bias_;

        size_t  kernels;
        
    public:
        convolutional(void) : weights_(), bias_()
        { }

        convolutional(matrix weights, matrix bias) :
        weights_(weights), bias_(bias)
        {
            #ifdef DEBUG_MODE
				if (weights.empty() || bias.empty() || 
					bias.get_row() != 1 || 
					bias.get_col() != weights.get_row())
					throw std::invalid_argument("linear: invalid shapes");
			#endif
        }

        /* Performs convolution using Frobenius inner product : https://en.wikipedia.org/wiki/Frobenius_inner_product
        conceptually, sum all elements of hadamrd product between input filter space 
        */
        void    forward(const matrix &X, matrix &Z)
        {

        }

        void    backward()
        {

        }

};

