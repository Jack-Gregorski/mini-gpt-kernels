import torch
from model import GPT, GPTConfig

torch.manual_seed(0)
base = GPT(GPTConfig()).cuda().eval()
fast = GPT(GPTConfig(use_triton=True)).cuda().eval()
fast.load_state_dict(base.state_dict())      # same weights

idx = torch.randint(0, 65, (4, 250), device='cuda')
with torch.no_grad():
    a, _, _ = base(idx)
    b, _, _ = fast(idx)
print('max diff:', (a - b).abs().max().item())
assert torch.allclose(a, b, atol=1e-4)