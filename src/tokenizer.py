import json
import numpy as np

def load_vocab_from_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

class AtomTokenizer:
    def __init__(self, vocab_counter, unk_token:str='X', top_k:int=-1):
        # Ensure consistent order against frequency
        sorted_vocab = sorted(vocab_counter.items(), key=lambda x: -x[1])

        if top_k != -1:
            assert 0 < top_k < len(sorted_vocab), f"top_k must be in (0, {len(sorted_vocab)}]"
            sorted_vocab = sorted_vocab[:top_k]

        self.itos = [x[0] for x in sorted_vocab]            # list: index to string
        self.stoi = {s: i for i, s in enumerate(self.itos)} # dict: string to index

        self.unk_token = unk_token
        if unk_token not in self.stoi:
            self.itos.append(unk_token)
            self.stoi[unk_token] = len(self.itos) - 1
        
        print(f"Atom vocab({len(self.itos)}): {self.itos}")

    def encode(self, atom_type):
        return self.stoi.get(atom_type, self.stoi[self.unk_token])

    def decode(self, idx):
        return self.itos[idx]

    def encode_batch(self, atom_list):
        if isinstance(atom_list[0], str):
            # flat list: ['C', 'O', 'N']
            return [self.encode(a) for a in atom_list]
        else:
            # nested list: [['C', 'O'], ['N', 'S']]
            return [[self.encode(a) for a in sublist] for sublist in atom_list]

    def decode_batch(self, idx_list):
        if isinstance(idx_list[0], int):
            return [self.decode(i) for i in idx_list]
        else:
            return [[self.decode(i) for i in sublist] for sublist in idx_list]

    def vocab_size(self):
        return len(self.itos)


if __name__ == "__main__":
    vocab_counter = load_vocab_from_json('vocab/atom_vocab.json')
    tokenizer = AtomTokenizer(vocab_counter, top_k=10)

    token = 'CL'
    token_id = tokenizer.encode(token)
    decoded_token = tokenizer.decode(token_id)
    print(f"token: {token}, encode: {token_id}, decode: {decoded_token}")

    tokens = ['CL', 'FE', 'C', 'O', 'AL']
    token_ids = tokenizer.encode_batch(tokens)
    decoded_tokens = tokenizer.decode_batch(token_ids)
    print(f"tokens: {tokens}, encode: {token_ids}, decode: {decoded_tokens}")

    tokens = np.array(['CL', 'FE', 'C', 'O', 'AL'])
    token_ids = tokenizer.encode_batch(tokens)
    decoded_tokens = tokenizer.decode_batch(token_ids)
    print(f"tokens: {tokens}, encode: {token_ids}, decode: {decoded_tokens}")
