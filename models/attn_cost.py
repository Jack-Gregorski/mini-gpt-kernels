import torch, triton
import torch.nn.functional as F

def manual(q, k, v):
    T = q.shape[2]
    mask = torch.tril(torch.ones(T, T, device=q.device)).bool()
    att = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
    return torch.softmax(att.masked_fill(~mask, float('-inf')), dim=-1) @ v

def builtin(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)

for T in [256, 512, 1024, 2048]:
    q, k, v = [torch.randn(8, 6, T, 64, device='cuda', dtype=torch.float16) for _ in range(3)]
    for name, fn in [('manual', manual), ('builtin', builtin)]:
        torch.cuda.reset_peak_memory_stats()
        ms = triton.testing.do_bench(lambda: fn(q, k, v))
        print(T, name, f'{ms:.2f} ms', f'{torch.cuda.max_memory_allocated() / 1024**2:.0f} MB')