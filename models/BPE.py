#imports

from collections import defaultdict


with open('data/tinyshakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read(50000)

ids = list(text.encode('utf-8'))
merges = {}
vocab = { i : bytes([i]) for i in range(256)}
def get_counts(ids):
    counts = defaultdict(int)
    for id_idx in range(len(ids) - 1):
        pair = (ids[id_idx], ids[id_idx + 1])
        counts[pair] += 1
    return counts

def merge(ids, pair, new_id):

    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i+=2
        else:
            new_ids.append(ids[i])
            i+=1
    return new_ids

def decode(ids):

    data = b''.join([vocab[i] for i in ids])

    return data.decode('utf-8', errors='replace')




for i in range(200):
    counts = get_counts(ids)



    most_frequent_pair = max(counts, key=counts.__getitem__)

    new_id = 256 + i

    ids = merge(ids, most_frequent_pair, new_id)


    merges[most_frequent_pair] = new_id
    vocab[new_id] = vocab[most_frequent_pair[0]] + vocab[most_frequent_pair[1]]


print("Vocabulary size:", len(vocab))

assert decode(ids) == text, "Decoded text does not match original text"
assert decode(list('héllo 👋'.encode('utf-8'))) == 'héllo 👋'

