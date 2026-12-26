import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, y_ptr, BLOCK_SIZE: tl.constexpr, n_cols, row_stride):

    pid = tl.program_id(axis=0)
    row_ptr = x_ptr + pid * row_stride

    col_offset = tl.arange(0, BLOCK_SIZE)

    input_ptrs = row_ptr + col_offset

    mask = col_offset < n_cols

    row = tl.load(input_ptrs, mask=mask, other=float('-inf'))

    row_minus_max = row - tl.max(row, axis=0)

    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)

    softmax = numerator / denominator

    output_ptr_start = y_ptr + pid * row_stride
    tl.store(output_ptr_start + col_offset, softmax, mask=mask)


def softmax(x):
    assert x.is_cuda, "Input tensor must be on CUDA device"
    assert x.dim() == 2, "Input tensor must be 2D"

    n_rows, n_cols = x.shape
    x = x.contiguous()
    y = torch.empty_like(x)

    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    grid = (n_rows,)
    row_stride = n_cols

    softmax_kernel[grid](x, y, BLOCK_SIZE, n_cols, row_stride)

    return y

x = torch.randn(1000, 250, device='cuda')
assert torch.allclose(softmax(x), torch.softmax(x, dim=-1), atol=1e-6)

x = torch.randn(64, 1000, device='cuda')
assert torch.allclose(softmax(x), torch.softmax(x, dim=-1), atol=1e-6)
print("Softmax computation is correct!")


