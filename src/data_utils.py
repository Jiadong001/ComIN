"""
Data input pipeline:
    pkl -> data -> data_list -> data_loader
"""

import time
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch_geometric.nn import radius_graph
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader, DynamicBatchSampler

try: # for notebooks/.ipynb import
    from .tokenizer import load_vocab_from_json, AtomTokenizer
    from .utils import read_pkl, setup_seed
except:
    from tokenizer import load_vocab_from_json, AtomTokenizer
    from utils import read_pkl, setup_seed


def has_duplicate_coords_numpy(coords, tol=1e-5):   # hash
    # Quantize to avoid float issues
    quantized = np.round(coords / tol).astype(np.int64)

    # Convert to tuples for hashing
    coord_tuples = [tuple(c) for c in quantized]

    # Track seen and duplicated coordinates
    seen = set()
    duplicates = set()
    for c in coord_tuples:
        if c in seen:
            duplicates.add(c)
        else:
            seen.add(c)

    for c in duplicates:
        print("[Warning] Found duplicate coord:", np.array(c) * tol)

    return len(duplicates) > 0


class PairData_v2(Data):
    """
    - Geometric graph: z(atom type), pos(atom coordinate), edge_index
    - suffix: _rec==receptor, _lig==ligand
    """
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'edge_index_rec':
            return self.z_rec.size(0)
        if key == 'edge_index_lig':
            return self.z_lig.size(0)
        return super().__inc__(key, value, *args, **kwargs)
    
    @property
    def num_nodes(self):
        num_nodes_rec = self.z_rec.size(0) if self.z_rec is not None else 0
        num_nodes_lig = self.z_lig.size(0) if self.z_lig is not None else 0
        return max(num_nodes_rec, num_nodes_lig)


def process_pairdata(
    items, 
    tokenizer, 
    vocab_size, 
    interaction_types:list=['protein-protein', 'protein-peptide', 'protein-smallmolecule'],
    create_graph:bool=False,   #! whether calculate x & edge_index & ... or not (time-consuming)
    float_onehot:bool=False,   #! x of EGNN must be float
    RADIUS_CUTOFF:float=4.5,
    MAX_NUM_NEIGHBORS:int=8
):
    data_list = []
    for item in tqdm(items, 'Processing'):
        if item['interaction_type'] not in interaction_types:
            continue

        """
        z: atom tokens (atomic numbers)
        x: node features (atom features)
        pos: atom coordinates
        edge_index: edges [source->target]
        edge_vec: vector from source to target
        edge_weight: edge features (distance from source to target)
        """
        # rec
        z_rec = np.array(tokenizer.encode_batch(item['rec_data']['atom_types'].tolist()))     # [natoms]
        z_rec = torch.from_numpy(z_rec)                                     # int64, if add .int() -> int32

        if has_duplicate_coords_numpy(item['rec_data']['atom_coords'], tol=1e-4):
            print(f"Skip overlapping coordinates: {item['id']} (rec)")
            continue
        pos_rec = torch.from_numpy(item['rec_data']['atom_coords']).float() # [natoms, 3]

        # lig
        z_lig = np.array(tokenizer.encode_batch(item['lig_data']['atom_types'].tolist()))     # [natoms]
        z_lig = torch.from_numpy(z_lig)                                     # int64, if add .int() -> int32
        
        if has_duplicate_coords_numpy(item['lig_data']['atom_coords'], tol=1e-4):
            print(f"Skip overlapping coordinates: {item['id']} (lig)")
            continue
        pos_lig = torch.from_numpy(item['lig_data']['atom_coords']).float() # [natoms, 3]

        if create_graph:
            # rec graph
            x_rec = F.one_hot(z_rec, num_classes=vocab_size)                # [natoms, vocab_size]
            if float_onehot:
                x_rec = x_rec.float()
            edge_index_rec = radius_graph(pos_rec, r=RADIUS_CUTOFF, max_num_neighbors=MAX_NUM_NEIGHBORS, loop=False)

            edge_vec_rec = pos_rec[edge_index_rec[0]] - pos_rec[edge_index_rec[1]]
            edge_weight_rec = torch.norm(edge_vec_rec, dim=-1, keepdim=True)
            edge_weight_rec = edge_weight_rec / RADIUS_CUTOFF
            
            # lig graph
            x_lig = F.one_hot(z_lig, num_classes=vocab_size)                # [natoms, vocab_size]
            if float_onehot:
                x_lig = x_lig.float()
            edge_index_lig = radius_graph(pos_lig, r=RADIUS_CUTOFF, max_num_neighbors=MAX_NUM_NEIGHBORS, loop=False)

            edge_vec_lig = pos_lig[edge_index_lig[0]] - pos_lig[edge_index_lig[1]]
            edge_weight_lig = torch.norm(edge_vec_lig, dim=-1, keepdim=True)
            edge_weight_lig = edge_weight_lig / RADIUS_CUTOFF

            data = PairData_v2(
                id=item['id'], pdb_id=item['pdb_id'],
                interaction_type=item['interaction_type'], 
                z_rec=z_rec, pos_rec=pos_rec, x_rec=x_rec, edge_index_rec=edge_index_rec, edge_weight_rec=edge_weight_rec,
                z_lig=z_lig, pos_lig=pos_lig, x_lig=x_lig, edge_index_lig=edge_index_lig, edge_weight_lig=edge_weight_lig,
                )
        else:
            data = PairData_v2(
                id=item['id'], pdb_id=item['pdb_id'],
                interaction_type=item['interaction_type'],
                z_rec=z_rec, pos_rec=pos_rec, 
                z_lig=z_lig, pos_lig=pos_lig,
                label=item.get('label', -1) #!
                )
        
        data_list.append(data)

    return data_list


def process_singledata(
    items, 
    tokenizer, 
    vocab_size, 
    key='rec_data', # 'rec_data' or 'lig_data'
    interaction_types:list=['protein-peptide', 'protein-protein', 'protein-smallmolecule'],
    create_graph:bool=False,   #! whether calculate x & edge_index & ... or not (time-consuming)
    float_onehot:bool=False,   #! x of EGNN must be float
    RADIUS_CUTOFF:float=4.5,
    MAX_NUM_NEIGHBORS:int=8
):
    data_list = []
    for item in tqdm(items, 'Processing'):
        if 'interaction_type' not in item.keys():   #!
            item['interaction_type'] = item['interaction']
        
        if item['interaction_type'] not in interaction_types:
            continue

        """
        z: atom tokens (atomic numbers)
        x: node features (atom features)
        pos: atom coordinates
        edge_index: edges [source->target]
        edge_vec: vector from source to target
        edge_weight: edge features (distance from source to target)
        """
        z = np.array(tokenizer.encode_batch(item[key]['atom_types'].tolist()))     # [natoms]
        z = torch.from_numpy(z)                                     # int64, if add .int() -> int32

        if has_duplicate_coords_numpy(item[key]['atom_coords'], tol=1e-4):
            print(f"Skip overlapping coordinates: {item['id']}")
            continue
        pos = torch.from_numpy(item[key]['atom_coords']).float() # [natoms, 3]

        if create_graph:
            # graph
            x = F.one_hot(z, num_classes=vocab_size)                # [natoms, vocab_size]
            if float_onehot:
                x = x.float()
            edge_index = radius_graph(pos, r=RADIUS_CUTOFF, max_num_neighbors=MAX_NUM_NEIGHBORS, loop=False)

            edge_vec = pos[edge_index[0]] - pos[edge_index[1]]
            edge_weight = torch.norm(edge_vec, dim=-1, keepdim=True)
            edge_weight = edge_weight / RADIUS_CUTOFF

            data = Data(
                id=item['id'], 
                # pdb_id=item['pdb_id'],
                interaction_type=item['interaction_type'], 
                z=z, pos=pos, x=x, edge_index=edge_index, edge_weight=edge_weight,
                label=item.get('label', -1)
                )
        else:
            data = Data(
                id=item['id'], 
                # pdb_id=item['pdb_id'],
                interaction_type=item['interaction_type'],
                z=z, pos=pos, 
                label=item.get('label', -1)
                )
        
        data_list.append(data)

    return data_list


def pairdata_loader(
    data_list, 
    fix_batchsize=True, 
    shuffle=False,
    drop_last=True,
    batch_size=128, 
    max_nodes=1000
    ):
    if fix_batchsize:
        loader = DataLoader(
            data_list, 
            batch_size=batch_size, 
            shuffle=shuffle,
            drop_last=drop_last,
            # follow_batch=['x_rec', 'x_lig']
            follow_batch=['z_rec', 'z_lig']
            )
    else:
        sampler = DynamicBatchSampler(
            data_list, 
            max_num=max_nodes, 
            mode="node",
            shuffle=shuffle,
            skip_too_big=True,
            num_steps=10000     # max_steps per epoch
            )
        loader = DataLoader(
            data_list, 
            batch_sampler=sampler,        
            #! batch_sampler option is mutually exclusive with batch_size, shuffle, sampler, and drop_last
            # follow_batch=['x_rec', 'x_lig'] # for *_batch and  *_ptr
            follow_batch=['z_rec', 'z_lig'] # for *_batch and  *_ptr
            )
    return loader


def singledata_loader(
    data_list, 
    fix_batchsize=True, 
    shuffle=False,
    drop_last=False,
    batch_size=128, 
    max_nodes=1000
    ):
    if fix_batchsize:
        loader = DataLoader(
            data_list, 
            batch_size=batch_size, 
            shuffle=shuffle,
            drop_last=drop_last,
            follow_batch=['z']
            )
    else:
        sampler = DynamicBatchSampler(
            data_list, 
            max_num=max_nodes, 
            mode="node",
            shuffle=shuffle,
            skip_too_big=True,
            num_steps=10000     # max_steps per epoch
            )
        loader = DataLoader(
            data_list, 
            batch_sampler=sampler,        
            #! batch_sampler option is mutually exclusive with batch_size, shuffle, sampler, and drop_last
            follow_batch=['z'] # for *_batch and  *_ptr
            )
    return loader


if __name__ == "__main__":
    t0 = time.time()

    print("Load atom tokenizer")
    vocab_counter = load_vocab_from_json('vocab/atom_vocab.json')
    tokenizer = AtomTokenizer(vocab_counter)
    vocab_size = tokenizer.vocab_size()

    print("Test data processor")
    pkl_dir = '../data_preparation/pkls'

    train_items = read_pkl(pkl_dir, 'train.pkl')
    train_data_list = process_pairdata(train_items, tokenizer, vocab_size, create_graph=False)
    print(len(train_data_list))
    print(train_data_list[:5])

    valid_items = read_pkl(pkl_dir, 'valid.pkl')
    valid_data_list = process_pairdata(valid_items, tokenizer, vocab_size)
    print(len(valid_data_list))

    test_items = read_pkl(pkl_dir, 'test.pkl')
    test_data_list = process_pairdata(test_items, tokenizer, vocab_size)
    print(len(test_data_list))

    external_items = read_pkl(pkl_dir, 'external.pkl')
    external_data_list = process_pairdata(external_items, tokenizer, vocab_size)
    print(len(external_data_list))

    print("Test data loader")
    setup_seed(42)
    train_loader = pairdata_loader(train_data_list, 
                                   fix_batchsize=True, batch_size=4, 
                                   drop_last=True, shuffle=True)
    print(len(train_loader))

    for batch in train_loader:
        print(batch)
        break

    delta_t = time.time() - t0
    print(f"Total processing time: {delta_t:.2f}s")
