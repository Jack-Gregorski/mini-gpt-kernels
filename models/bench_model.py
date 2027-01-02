import csv
import os
import torch
import triton
from model import GPT, GPTConfig      # also makes kernels/ importable
from bench import peak_mb

torch.manual_seed(0)
base = GPT(GPTConfig()).cuda().eval()
fast = GPT(GPTConfig(use_triton=True)).cuda().eval()
fast.load_state_dict(base.state_dict())

idx = torch.randint(0, 65, (64, 256), device='cuda')
rows = []
with torch.no_grad():
    for name, model in [('torch', base), ('triton', fast)]:
        run = lambda: model(idx)
        run()                                       # compile kernels first
        ms = triton.testing.do_bench(run, rep=2000)
        mb = peak_mb(run)
        rows.append({'version': name, 'ms': ms, 'peak_mb': mb})
        print(f'{name}: {ms:.1f} ms, {mb:.0f} MB')

print(f"saved {rows[0]['ms'] - rows[1]['ms']:.1f} ms, "
      f"{rows[0]['ms'] / rows[1]['ms']:.2f}x faster")

os.makedirs('results', exist_ok=True)
with open('results/full_model.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)