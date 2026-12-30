import torch, triton
import triton.language as tl


@triton.jit
def layernorm_kernel(x_ptr, y_ptr, gamma_ptr, beta_ptr, BLOCK_SIZE: tl.constexpr, n_cols, epsilon = 1e-5):

    pid = tl.program_id(axis=0)

    start_ptr = x_ptr + pid * n_cols

    col_offset = tl.arange(0, BLOCK_SIZE)

    input_ptrs = start_ptr + col_offset

    gamma_inputs = gamma_ptr + col_offset

    beta_inputs = beta_ptr + col_offset

    mask = col_offset < n_cols

    row = tl.load(input_ptrs, mask=mask, other=0)
    gamma = tl.load(gamma_inputs, mask=mask,other=0)
    beta = tl.load(beta_inputs, mask=mask,other=0)


    mu = tl.sum(row, axis = 0) / n_cols



    row_minus_mu = tl.where(mask, row - mu, 0)

    sigma = tl.sum(row_minus_mu* row_minus_mu, axis=0) / n_cols

    output = row_minus_mu * tl.rsqrt(sigma + epsilon)

    output = output * gamma + beta

    output_ptr_start = y_ptr + pid * n_cols

    tl.store(output_ptr_start + col_offset, output, mask=mask)





def layerNorm(x,gamma,beta):

    B, T, C = x.shape

    x_flat = x.contiguous().view(B*T,C)

    assert x_flat.is_cuda
    assert x_flat.dim() == 2

    y = torch.empty_like(x_flat)

    BLOCK_SIZE = triton.next_power_of_2(C)

    grid = (B*T,)

    layernorm_kernel[grid](x_flat,y,gamma,beta, BLOCK_SIZE, C)

    return y.view(B,T,C)







