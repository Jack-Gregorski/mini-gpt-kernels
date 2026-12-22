import torch, triton

def bench(name, ref_fn, test_fn, input_fn):

    x = input_fn()

    err = (ref_fn(x) - test_fn(x)).abs().max().item()

    ms = {}

    for label, fn in [("torch", ref_fn), ("triton", test_fn)]:
        ms[label] = triton.testing.do_bench(lambda: fn(x))
        mem = torch.cuda.max_memory_allocated() / 1024**2
        print(f"{label}: {ms[label]:.2f} ms, {mem:.2f} MB")

    print(f"the maximum difference between torch and triton is {err}")

if __name__ == "__main__":
    make = lambda: torch.randn(64*6*256,256, device="cuda")

    sm = lambda x: torch.softmax(x, dim=-1)
    bench('dummy',sm,sm,make)