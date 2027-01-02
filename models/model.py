import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "kernels"))
from softmax_attn import causal_softmax
from layernorm import layerNorm
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    use_triton: bool = False

    @property
    def head_size(self):
        return self.n_embd // self.n_head




class CausalSelfAttention(nn.Module):


    mask: torch.Tensor

    def __init__(self,config):


        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(config.block_size, config.block_size).view(1,1,config.block_size, config.block_size)))
        self.use_triton = config.use_triton
    def forward(self, x, cache=None):

        if self.use_triton and torch.is_grad_enabled():
            raise RuntimeError("Triton kernels are forward only: use torch.no_grad()")
        B, T, C = x.shape

        q, k, v = self.c_attn(x).split(C,dim=2)

        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1,2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1,2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1,2)

        past = 0
        if cache is not None:
            k_old, v_old = cache
            past = k_old.shape[2]
            k = torch.cat((k_old, k), dim=2)
            v = torch.cat((v_old, v), dim=2)

        attn = (q @ k.transpose(-2,-1)) * k.shape[-1]**-0.5

        if self.use_triton and cache is None:
            attn = causal_softmax(attn)
        else:
            attn = attn.masked_fill(self.mask[:,:,past:past+T,:past+T] == 0, float('-inf'))
            attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        y = attn @ v
        y = y.transpose(1,2).contiguous().view(B,T,C)

        return self.resid_dropout(self.proj(y)), (k,v)


def apply_ln(ln, x, use_triton):

    if use_triton:
        return layerNorm(x, ln.weight, ln.bias)
    else:
        return ln(x)


class FeedForward(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4* config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self,config, ):
        super().__init__()
        self.use_triton = config.use_triton
        self.sa = CausalSelfAttention(config)
        self.ffwd = FeedForward(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x, cache=None):
        attn_out, new_cache = self.sa(apply_ln(self.ln1, x, self.use_triton), cache=cache)
        x = x + attn_out
        x = x + self.ffwd(apply_ln(self.ln2, x, self.use_triton))
        return x, new_cache
class GPT(nn.Module):

    def __init__(self,config):
        super().__init__()
        self.config = config

        self.token_embedding_table = nn.Embedding(config.vocab_size,config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(self, idx, targets=None, caches=None):

        B, T = idx.shape

        past = 0
        if caches is not None:
            past = caches[0][0].shape[2]


        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(past, past+T, device=idx.device))
        x = tok_emb + pos_emb
        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = None
            if caches is not None:
                cache = caches[i]
                x, new_cache = block(x, cache=cache)
                new_caches.append(new_cache)
            else:
                x, new_cache = block(x)
                new_caches.append(new_cache)
        x = apply_ln(self.ln_f, x, self.config.use_triton)
        logits = self.lm_head(x)


        if targets is None:
            loss = None
        else:

            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss, new_caches

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        logits, _, caches = self(idx)
        for _ in range(max_new_tokens):

            probs = F.softmax(logits[: , -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

            if idx.shape[1] > self.config.block_size:
                break
            logits, _, caches = self(idx_next, caches=caches)
        return idx
    @torch.no_grad()
    def generate_no_cache(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


