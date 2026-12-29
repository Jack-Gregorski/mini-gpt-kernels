import torch

def chunked_attention(scores, values, chunk_size):

    m = float('-inf')
    s = 0
    o = 0
    for i in range(0, len(scores), chunk_size):

        sc = scores[i:i+chunk_size]
        va = values[i:i+chunk_size]

        m_new = max(m, *sc)

        s *= torch.exp(m-m_new)
        o *= torch.exp(m-m_new)

        f = torch.exp(sc-m_new)

        o_new = f * va

        s+=sum(f)
        o += sum(o_new)

        m = m_new

    return o/s


scores = torch.tensor([1.0, 3.0, 5.0, 2.0, 0.5, 4.0])   # how relevant is each token?
values = torch.tensor([10., 20., 30., 40., 50., 60.])

expected = (torch.softmax(scores, dim=0) * values).sum()

print(f"Expected Values: {expected}")

print(f"observed Values: {chunked_attention(scores, values, 5)}")











