import torch
import torch.nn as nn

class LoRALinear(nn.Module):

    def __init__(self, linear, r=8, alpha=16):

        super().__init__()

        self.d_in = linear.in_features
        self.d_out = linear.out_features
        self.linear = linear
        self.linear.requires_grad_(False)

        self.r = r
        self.alpha = alpha

        self.A = nn.Parameter(torch.randn(self.d_in, r))
        self.B = nn.Parameter(torch.zeros(r, self.d_out))

    def forward(self, x):

        W = x @ self.A @ self.B * self.alpha/self.r

        return self.linear(x) + W


layer = nn.Linear(384, 1152, bias = False)

x = torch.randn(384)

LoRA = LoRALinear(layer)

LoRA.B.data.normal_()
assert torch.allclose(layer(x), LoRA(x))


trainable = sum(p.numel() for p in LoRA.parameters() if p.requires_grad)
print(trainable)

