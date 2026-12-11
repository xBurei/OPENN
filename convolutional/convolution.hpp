#pragma once

#include "../matrix/matrix.hpp"
#include <cstring>

typedef struct  s_kernels_info
{
    uint8_t count;
    uint8_t size;
    uint8_t stride;
    uint8_t padding;
}               t_kernel_info;

/*
 @TODO :    - check for degenerate values for stride, k size, padding (put hard limits on them ?)
            - start building tests for conv layer
            - INIT_FUNCS for kernels
            - add lecun's tanh
            - max pooling
            - understand backprog for cnns
            - FINISH IM2COL IMPL <-----
            - add other cmputations methods for ccns i.e im2row kn2col kn2row
 */

class convolutional
{
    private:
        matrix  weight_;     //kernels, actual weights composing them
        matrix  bias_;       //biases

        matrix  dW;
        matrix  dB;

        /*  For now we only support single channel input/output
            iirc we would need to update matrices class to have 3+ axis tensors, or use Eigen
        */
        uint8_t maps_;

        //kernel metadata : necessary for convolution
        t_kernel_info   kernel_;

        //forbidden, must provide kernel data
        convolutional(void) { }

    public:

        convolutional(matrix weights, matrix bias, uint8_t maps, t_kernel_info k_info) :
        weight_(weights), bias_(bias), kernel_(k_info), maps_(maps)
        {
            #ifdef DEBUG_MODE
				if (weights.empty() || bias.empty() || 
					bias.get_row() != 1 || 
					bias.get_col() != weights.get_row())
					throw std::invalid_argument("convolutional: invalid shapes");
			#endif
        }

        /* https://iq.opengenus.org/im2col/ good opti for convolutions on CPU */
        void    im2col(const matrix &X, float *patches)
        {
            int         K = kernel_.size;
            size_t      S = kernel_.stride;
            size_t      P = kernel_.padding;
            size_t      patch_size = K * K;

            size_t      padded_H = (X.get_row() + 2 * P);
            size_t      padded_W = (X.get_col() + 2 * P);

            //padding img
            float   padded_img[padded_H * padded_W] = { 0.f };
            matrix  padded(padded_img, padded_H, padded_W);

            for (size_t r = 0; r < X.get_row(); r++)
                for (size_t c = 0; c < X.get_col(); c++)
                {
                    padded.at(r + P, c + P) = X.at(r, c);
                }

            //filling patch matrix : each row (K^2 successive elements) is a patch
            size_t i = 0;

            for (size_t r = 0; r < X.get_row(); r++)
                for (size_t c = 0; c < X.get_col(); c++)
                    for (int kR = -K/2; kR <= K/2; kR++)
                        for (int kC = -K/2; kC <= K/2; kC++)
                        {
                            patches[i++] = padded.at(r * S + kR, c * S + kC);
                        }

            
        }

        /* Perform convolution using Frobenius inner product : https://en.wikipedia.org/wiki/Frobenius_inner_product
        conceptually, sum all elements of hadamrd product between input and kernel, in practice im2col good*/
        void    forward(const matrix &X, matrix &Z)
        {
            size_t      K = kernel_.size;
            size_t      S = kernel_.stride;
            size_t      P = kernel_.padding;

            /*  Height of a feature map : (H_in * 2 * padding - kernel_size) / (stride + 1) 
                Same for it's width in respect to input width
            */
            int         H_out = (X.get_row() + 2 * P - K) / (S + 1);
            int         W_out = (X.get_col() + 2 * P - K) /  (S + 1);

            // All patches for each kernel to use for each convolution op. flattened. filled by im2row
            float   patches[H_out * W_out * K * K] = {0.f}; //Don't account for channel yet (channel = 1)

            
        }

        void    backward()
        {

        }

        //getters
        matrix          &weight(void)           { return (weight_); }
        matrix          &bias(void)             { return (bias_); }
        const matrix    &weight(void) const     { return (weight_); }
        const matrix    &bias(void) const       { return (bias_); }
};

