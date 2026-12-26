import torch

logits = torch.rand(5)

def sample(logits, temperature=1.0, top_k=None, top_p=None):

    if temperature <= 0:
        raise ValueError("Invalid temperature value. Temperature must be greater than 0.")

    logits = logits / temperature

    if top_k is not None:
        if top_k <= 0:
            raise ValueError("Invalid top_k value. top_k must be greater than 0.")
        top_k = min(top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k).values[-1]
        logits[indices_to_remove] = float('-inf')

    if top_p is not None:
        if top_p <= 0 or top_p > 1:
            raise ValueError("Invalid top_p value. top_p must be between 0 and 1.")
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = (cum_probs - sorted_probs) >= top_p

        logits[sorted_indices[sorted_indices_to_remove]] = float('-inf')

    probabilities = torch.softmax(logits, dim=-1)

    return torch.multinomial(probabilities, num_samples=1).item()


logits = torch.tensor([2.0, 1.0, 0.5, -1.0])
print({sample(logits, top_k=1) for _ in range(1000)})     # {0}
print({sample(logits, top_p=0.8) for _ in range(1000)})   # {0, 1}
print({sample(logits, top_p=0.5) for _ in range(1000)})   # {0}