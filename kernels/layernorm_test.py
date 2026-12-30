import torch
import torch.nn.functional as F
from layernorm import layerNorm

import csv
import os

from bench import bench

shapes = [(2,3,5),(8,256,384),(64,256,384),(64,256,512),(64,1024,384)]

rows = []
for B,T,C in shapes:

    input_fn = lambda: torch.randn(B,T,C, device='cuda') + 5

    gamma = torch.randn(C, device='cuda')

    beta = torch.randn(C, device='cuda')

    ref_fn = lambda n: F.layer_norm(n, (C,), weight=gamma, bias=beta)
    test_fn = lambda n : layerNorm(n, gamma, beta)

    name, err, ms, mem = bench("Layer Norm Test", ref_fn, test_fn, input_fn)

    rows.append({
        'B': B,
        'T': T,
        'C': C,
        'torch_ms': ms['torch'],
        'triton_ms': ms['triton'],
        'torch_mb': mem['torch'],
        'triton_mb': mem['triton'],
        'max_err': err,
    })

os.makedirs('results/layer_norm', exist_ok=True)
with open('results/layer_norm/results.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)