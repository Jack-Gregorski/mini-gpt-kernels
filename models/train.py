

if __name__ == "__main__":
    import torch
    import os
    from dataclasses import asdict
    from model import GPT, GPTConfig
    import csv

    # Hyperparameters
    batch_size = 64
    max_iters = 3000
    eval_interval = 300
    learning_rate = 3e-4
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    eval_iters = 200


    with open('data/tinyshakespeare.txt', 'r', encoding='utf-8') as f:
        text = f.read()


    chars = sorted(list(set(text)))

    config = GPTConfig(vocab_size=len(chars))
    block_size = config.block_size


    stoi = {ch: i for i,ch in enumerate(chars)}
    itos = {i: ch for i,ch in enumerate(chars)}

    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])



    data = torch.tensor(encode(text), dtype=torch.long)



    n = int(0.9*len(data))

    train_data = data[:n]
    val_data = data[n:]



    torch.manual_seed(1337)



    def get_batch(split):
        data = train_data if split == 'train' else val_data

        idx = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([data[i:i+block_size] for i in idx])
        y = torch.stack([data[i+1:i+block_size+1] for i in idx])
        x, y = x.to(device), y.to(device)
        return x, y


    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                X, Y = get_batch(split)
                logits, loss, new_caches = model(X, Y)
                losses[k] = loss.item()
            out[split] = losses.mean()
        model.train()
        return out


    model = GPT(config).to(device)






    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    history = []
    for iter in range(max_iters):

        if iter % eval_interval == 0:
            losses = estimate_loss()
            history.append((iter, losses['train'].item(), losses['val'].item()))
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        xb, yb = get_batch('train')

        logits, loss, new_caches = model(xb,yb)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()
        optimizer.step()



    os.makedirs('checkpoints', exist_ok=True)

    torch.save({
        'model' : model.state_dict(),
        'config' : asdict(config),
        'stoi' : stoi,
        'itos' : itos,
        'iter' : max_iters,},
        'checkpoints/gpt.pt')


    with open('checkpoints/losses.csv', 'w', newline='') as f:
        csv.writer(f).writerows([('iter', 'train', 'val'), *history])

    context = torch.zeros((1,1), dtype=torch.long, device=device)
    print(decode(model.generate(context, max_new_tokens=500)[0].tolist()))

