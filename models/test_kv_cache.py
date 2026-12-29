import torch

from model import GPT, GPTConfig

model = GPT(GPTConfig())
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

model.eval()
idx = torch.randint(0, 65, (1, 50), device=device)
with torch.no_grad():
    full, _, _ = model(idx)
    caches, steps = None, []
    for t in range(50):
        logits, _, caches = model(idx[:, t:t+1], caches=caches)
        steps.append(logits)
assert torch.allclose(full, torch.cat(steps, dim=1), atol=1e-4)


start = torch.zeros((1, 1), dtype=torch.long, device=device)
torch.manual_seed(0); a = model.generate(start, 100)
torch.manual_seed(0); b = model.generate_no_cache(start, 100)
assert torch.equal(a, b)

import time
model.eval()
start = torch.zeros((64, 1), dtype=torch.long, device=device)
model.generate(start, 20)    # warm-up

for name, fn in [("no cache", model.generate_no_cache), ("cache", model.generate)]:
    torch.manual_seed(0)
    torch.cuda.synchronize()
    t0 = time.time()
    fn(start, 200)
    torch.cuda.synchronize()
    print(f"{name}: {time.time() - t0:.2f} s")