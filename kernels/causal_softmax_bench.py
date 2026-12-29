import torch
import csv
import os

from bench import bench
from softmax_attn import causal_softmax
T = [128,256,512,1024,2048]

rows = []
for t in T:

    mask = ~torch.tril(torch.ones(t,t, device='cuda')).bool()


    make_x = lambda : torch.randn(8,6,t,t, device = 'cuda')

    ref_fn = lambda x : torch.softmax(x.masked_fill(mask, float('-inf')), dim=-1)

    name, err, ms, mem = bench('Causal Softmax Test', causal_softmax, ref_fn, make_x)

    rows.append({
        'T': t,
        'torch_ms': ms['torch'],
        'triton_ms': ms['triton'],
        'torch_mb': mem['torch'],
        'triton_mb': mem['triton'],
        'max_err': err,
    })
os.makedirs('results/causal_softmax', exist_ok=True)
with open('results/causal_softmax/results.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)



