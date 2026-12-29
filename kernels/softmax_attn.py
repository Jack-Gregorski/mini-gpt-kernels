import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr, n_cols):

    pid = tl.program_id(axis=0)

    row_in_seq = pid % n_cols

    start_ptr = x_ptr + pid * n_cols

    col_offset = tl.arange(0, BLOCK_SIZE)


    input_ptrs = start_ptr + col_offset

    mask = col_offset <= row_in_seq

    row = tl.load(input_ptrs, mask=mask, other=float('-inf'))

    row_minus_max = row - tl.max(row, axis=0)

    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)

    softmax = numerator / denominator

    output_ptr_start = y_ptr + pid * n_cols
    output_mask = col_offset < n_cols
    tl.store(output_ptr_start + col_offset, softmax, mask=output_mask)


def causal_softmax(scores):

    B, H, T, _ = scores.shape
    x = scores.contiguous().view(B * H * T, T)
    assert x.is_cuda, "Input tensor must be on CUDA device"
    assert x.dim() == 2, "Input tensor must be 2D"




    y = torch.empty_like(x)



    BLOCK_SIZE = triton.next_power_of_2(T)
    grid = (B*H*T,)


    softmax_kernel[grid](x, y, BLOCK_SIZE, T)

    return y.view(B, H, T, T)



