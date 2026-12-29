import torch, triton
def peak_mb(fn):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    return (torch.cuda.max_memory_allocated() - before) / 1024**2

def bench(name, ref_fn, test_fn, input_fn):

    x = input_fn()

    err = (ref_fn(x) - test_fn(x)).abs().max().item()

    assert err < 1e-5

    ms = {}
    mem = {}
    for label, fn in [("torch", ref_fn), ("triton", test_fn)]:
        ms[label] = triton.testing.do_bench(lambda: fn(x))
        mem[label] = peak_mb(lambda: fn(x))
        #print(f"{label}: {ms[label]:.2f} ms, {mem[label]:.2f} MB")

    #print(f"the maximum difference between torch and triton is {err}")

    return name, err, ms, mem
if __name__ == "__main__":
    make = lambda: torch.randn(64*6*256,256, device="cuda")

    sm = lambda x: torch.softmax(x, dim=-1)
    print(bench('dummy',sm,sm,make))