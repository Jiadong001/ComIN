"""
- loss function
- data agumentation methods
- evaludation metrics
- training & evaluation step
"""
import os
import numpy as np
import random
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.pool import global_mean_pool
from sklearn.metrics import roc_auc_score, average_precision_score, auc, precision_recall_curve

try: # for notebooks/.ipynb import
    from .egnn_clean import EGNN
    from .pyg_visnet_modified import ViSNet
    from .early_stopping import EarlyStopping

    from .tokenizer import load_vocab_from_json, AtomTokenizer
    from .data_utils import process_pairdata, pairdata_loader
    from .model import SimCLREGNN
    from .utils import read_pkl, setup_seed, get_configs
except:
    from egnn_clean import EGNN
    from pyg_visnet_modified import ViSNet
    from early_stopping import EarlyStopping

    from tokenizer import load_vocab_from_json, AtomTokenizer
    from data_utils import process_pairdata, pairdata_loader
    from model import SimCLREGNN
    from utils import read_pkl, setup_seed, get_configs


# Loss
# TODO: 改名 infonce
def info_nce_loss_v2(p1, p2, device, temperature=0.07):
    assert p1.shape == p2.shape, "Feature dimensions must match."

    batch_size = p1.shape[0]
    # labels = torch.cat([torch.arange(batch_size) for i in range(n_views)], dim=0) # n_views 多视角

    # Normalize embeddings: a / torch.norm(a, dim=1, keepdim=True)
    p1 = F.normalize(p1, dim=1, eps=1e-6)
    p2 = F.normalize(p2, dim=1, eps=1e-6)
    assert not torch.isnan(p1).any(), "NaN after normalization (p1)"
    assert not torch.isnan(p2).any(), "NaN after normalization (p2)"

    # Similarity matrix (Cosine similarity)
    logits = torch.matmul(p1, p2.T)  # [N, N]
    assert not torch.isnan(logits).any(), "NaN in similarity matrix"

    logits = logits / temperature
    labels = torch.arange(batch_size, device=device) # [N]

    return logits, labels


# Metrics
# TODO: 合并到 evaluation_metrics 中
def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


# TODO: 删减 compute_auc=True
def evaluation_metrics(output, target, topk=(1,), compute_auroc=True, compute_auprc=True):
    """
    Compute top-k accuracy, AUROC, and AUPRC.
    
    Args:
        output: Tensor of shape [N, C], raw logits or probabilities.
        target: Tensor of shape [N], ground-truth labels (int).
        topk: tuple of top-k values for accuracy.
        compute_auc: whether to compute AUROC or AUPRC.
    
    Returns:
        A dictionary with top-k accuracy, AUROC, and AUPRC.
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        num_classes = output.size(1)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()  # shape [maxk, N]
        correct = pred.eq(target.view(1, -1).expand_as(pred))  # shape [maxk, N]

        metrics = {}

        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            acc = correct_k.mul_(100.0 / batch_size).item()
            metrics[f'top{k}_acc'] = acc

        # Compute AUROC and AUPRC if applicable
        if compute_auroc or compute_auprc:
            try:
                y_true = target.cpu().numpy()
                # y_score = torch.softmax(output, dim=1).cpu().numpy()
                y_score = output.cpu().numpy()
                # print(y_true, y_score)

                if num_classes == 2:
                    # y_score_binary = y_score[:, 1]  # Prob for class 1
                    y_score_binary = np.concatenate((y_score[:, 0], y_score[:, 1]), axis=0)
                    y_true = np.concatenate(((1+y_true)%2, y_true), axis=0)
                    # print(y_true, y_score_binary)
                    if compute_auroc:
                        metrics['auroc'] = roc_auc_score(y_true, y_score_binary)
                    if compute_auprc:
                        metrics['auprc'] = average_precision_score(y_true, y_score_binary)
                        # precision, recall, _ = precision_recall_curve(y_true, y_score_binary)
                        # metrics['auprc']  = auc(recall, precision)
                else:
                    # Multi-class AUROC/AUPRC (One-vs-Rest)
                    if compute_auroc:
                        # metrics['auroc'] = roc_auc_score(y_true, y_score, multi_class='ovr')
                        metrics['auroc'] = None
                    if compute_auprc:
                        # metrics['auprc'] = average_precision_score(y_true, y_score, average='macro')
                        metrics['auprc'] = None

            except Exception as e:
                print(f"[Warning] AUROC/AUPRC computation failed: {e}")
                if compute_auroc:
                    metrics['auroc'] = None
                if compute_auprc:
                    metrics['auprc'] = None

        return metrics


# Data agumentation
def perturb_coords(coords, noise_std:float=0.1):
    if noise_std > 0:
        return coords + noise_std * torch.randn_like(coords)
    else:
        return coords


def crop_subgraph(coords, atom_types, batch, keep_ratio=0.9):
    """
    Randomly crops a subgraph from the atomic graph by keeping a subset of nodes.

    Args:
        coords (Tensor): Tensor of shape [N, 3], atomic coordinates.
        atom_types (Tensor or List): Tensor/List of shape [N], atom types.
        batch (Tensor): Tensor of shape [N], batch indices for each atom.
        keep_ratio (float): Proportion of atoms to retain (default: 0.9).

    Returns:
        Tuple[Tensor, Tensor, Tensor]: Cropped (coords, atom_types, batch), all sorted by index.
    """
    N = coords.size(0)
    k = max(1, int(N * keep_ratio))

    # Randomly sample k atoms
    idx = torch.randperm(N)[:k]

    #! Sort indices to maintain order (required by `radius_graph`)
    idx_sorted, _ = torch.sort(idx, descending=False)

    return coords[idx_sorted], atom_types[idx_sorted], batch[idx_sorted]


# training & evaluation step
# TODO: 精简
def run_epoch(model, loader, criterion, optimizer, device, 
              temperature=0.07, topk=(1, 5), mode='Train', verbose=True):

    assert mode in ['Train', 'Valid', 'Test', 'External', 'Relax', 
                    'Test-relax', 'External-relax', 'Test-esmfold'], f"Invalid mode: {mode}"
    model.train() if mode == 'Train' else model.eval()

    natoms = []
    # nedges = []
    nbatches = []
    losses = []
    top1_accs, top5_accs = [], []
    max_grad_norm = 10.0
    max_p_norm = 100.0
    i_step = 0
    val_logits, val_labels = [], []
    val_metrics = {}
    for batch in tqdm(loader, mode):
        i_step += 1
        natoms.append(max(batch.z_rec.shape[0], batch.z_lig.shape[0]))
        # nedges.append(max(batch.edge_index_rec.shape[1], batch.edge_index_lig.shape[1]))
        nbatches.append(batch.z_rec_batch[-1].item() + 1)
        batch = batch.to(device)

        try:
            if mode == 'Train':
                if i_step % 2 == 1:
                    p1, p2, z1, z2 = model(
                        batch.z_rec, batch.pos_rec, batch.z_rec_batch,
                        batch.z_lig, batch.pos_lig, batch.z_lig_batch,
                    )
                else:
                    pos_rec_aug, z_rec_aug, z_rec_batch_aug = crop_subgraph(
                        batch.pos_rec, 
                        batch.z_rec, 
                        batch.z_rec_batch, 
                        keep_ratio=0.9
                        )
                    pos_lig_aug, z_lig_aug, z_lig_batch_aug = crop_subgraph(
                        batch.pos_lig, 
                        batch.z_lig, 
                        batch.z_lig_batch, 
                        keep_ratio=0.9
                        )
                    assert (z_rec_batch_aug.unique() == batch.z_rec_batch.unique()).all()
                    assert (z_lig_batch_aug.unique() == batch.z_lig_batch.unique()).all()

                    p1, p2, z1, z2 = model(
                        z_rec_aug, pos_rec_aug, z_rec_batch_aug,
                        z_lig_aug, pos_lig_aug, z_lig_batch_aug,
                    )
                    ### 3. Mask atom types
                    # unk_token_id = 8
                    # z_rec_aug = mask_node_features(batch.z_rec, unk_token_id, mask_prob=0.1)
                    # z_lig_aug = mask_node_features(batch.z_lig, unk_token_id, mask_prob=0.1)
                    # # print(sum(z_rec_aug==unk_token_id), batch.z_rec.shape)

                    # p1, p2, z1, z2 = model(
                    #     z_rec_aug, batch.pos_rec, batch.z_rec_batch,
                    #     z_lig_aug, batch.pos_lig, batch.z_lig_batch,
                    # )
                
                if (torch.norm(p1, dim=1).max() > max_p_norm) or (torch.norm(p2, dim=1).max() > max_p_norm):
                    print(f"[Warning] Skipping batch with large p_norm: {batch}")
                    continue
                
                p2 = p2.flip(dims=[-1]) #! reverse
                logits, labels = info_nce_loss_v2(p1, p2, device, temperature=temperature)
                loss = criterion(logits, labels)

                #* Augmented data
                ### 1. Perturb atom coordinates
                # pos_rec_aug = perturb_coords(batch.pos_rec, noise_std=0.1)
                # pos_lig_aug = perturb_coords(batch.pos_lig, noise_std=0.1)
                # assert pos_rec_aug.shape == batch.pos_rec.shape

                # p1_aug, p2_aug, z1_aug, z2_aug = model(
                #     batch.z_rec, pos_rec_aug, batch.z_rec_batch,
                #     batch.z_lig, pos_lig_aug, batch.z_lig_batch,
                # )
                #* End

                # check loss
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"[Warning] Skipping batch with invalid loss: {batch}")
                    continue
                losses.append(loss.item())

                # update model parameters
                optimizer.zero_grad()
                loss.backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=max_grad_norm, norm_type=2.0)
                if verbose and grad_norm > max_grad_norm:
                    with open('grad_clip.log', 'a+') as f:
                        f.write(f"[Gradient Clipping] Step-{i_step} norm before clip: {grad_norm:.2f}\n")
                
                optimizer.step()
            else:
                with torch.no_grad():
                    # TODO: 加噪
                    p1, p2, z1, z2 = model(
                        batch.z_rec, batch.pos_rec, batch.z_rec_batch,
                        batch.z_lig, batch.pos_lig, batch.z_lig_batch,
                    )
                    
                    p2 = p2.flip(dims=[-1]) #! reverse
                    logits, labels = info_nce_loss_v2(p1, p2, device, temperature=temperature)
                    loss = criterion(logits, labels)

                    # check loss
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"[Warning] Skipping batch with invalid loss: {batch}")
                        continue
                    losses.append(loss.item())

                    # calculate accuracy
                    accs = accuracy(logits, labels, topk=topk)
                    top1_accs.append(accs[0].item())
                    if len(accs) > 1:
                        top5_accs.append(accs[1].item())
                    
                    # collect logits and labels for evaluation
                    val_logits.append(logits.cpu())
                    val_labels.append(labels.cpu())

        except Exception as e:
            print(f"Error: {e}")
            try:
                torch.cuda.empty_cache()
            except:
                print("- Can not empty cuda cache")
            continue
    
    if mode != 'Train':
        # Concatenate all logits and labels for evaluation
        val_logits = torch.cat(val_logits, dim=0)
        val_labels = torch.cat(val_labels, dim=0)

        # Calculate metrics
        val_metrics = evaluation_metrics(val_logits, val_labels, topk=topk)
        print(val_metrics)
    else:
        val_metrics = None
    
    if verbose:
        print(f"max batch_size: {max(nbatches)}", end='|')
        print(f"max atoms: {max(natoms)}", end='|')
        # print(f"max edges: {max(nedges)}", end='|')
        print(f"number of samples: {sum(nbatches)}", end='|')
        print(f"min loss: {min(losses):.4f}", end='|')
        if len(top1_accs) > 0:
            print(f"min top1 acc: {min(top1_accs):.4f}")

    # TODO: loss 精度问题
    return sum(losses)/len(losses), losses, top1_accs, top5_accs, val_metrics


if __name__ == "__main__":
    configs = get_configs()
    print(configs)
    experiment_name = "{}_{}layers_{}dim_{}hidden_{}neighbors/lr{}_bs{}_noise{}_ratio{}".format(
        configs['egnn_type'], configs['n_layers'], configs['n_output_dim'], configs['n_hidden_dim'], configs['max_num_neighbors'],
        configs['lr'], configs['batch_size'], configs['noise_std'], configs['keep_ratio']
    )
    print(experiment_name)

    print("Load atom tokenizer")
    vocab_counter = load_vocab_from_json(configs['vocab_path'])
    tokenizer = AtomTokenizer(vocab_counter, top_k=configs['vocab_size'])
    vocab_size = tokenizer.vocab_size()

    print("Process data")
    train_items = read_pkl(configs['pkl_dir'], 'train.pkl')
    train_data_list = process_pairdata(train_items, tokenizer, vocab_size, 
                                       interaction_types=configs['interaction_types'])
    print(len(train_data_list))
    print(train_data_list[:5])

    valid_items = read_pkl(configs['pkl_dir'], 'valid.pkl')
    valid_data_list = process_pairdata(valid_items, tokenizer, vocab_size, 
                                       interaction_types=configs['interaction_types'])
    print(len(valid_data_list))

    print("Load data loader")
    setup_seed(configs['seed'])
    train_loader = pairdata_loader(train_data_list, 
                                   fix_batchsize=True, batch_size=configs['batch_size'], 
                                   drop_last=True, shuffle=True)
    print(len(train_loader))

    valid_loader = pairdata_loader(valid_data_list, 
                                   fix_batchsize=True, batch_size=configs['batch_size'], 
                                   drop_last=True, shuffle=True)
    print(len(valid_loader))

    for batch in train_loader:
        print(batch)
        break

    print("Load model")
    model = SimCLREGNN(
        # VisNet
        lmax=1,
        num_heads=8,
        num_layers=configs['n_layers'],
        hidden_channels=configs['n_hidden_dim'],
        output_channels=configs['n_output_dim'],
        num_rbf=32,
        max_z=vocab_size,
        cutoff=configs['radius_cutoff'],
        max_num_neighbors=configs['max_num_neighbors'],
        # coord noise
        noise_std=configs['noise_std']
    )
    device = torch.device(configs['device'] if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=configs['lr'])
    criterion = torch.nn.CrossEntropyLoss()

    os.makedirs(os.path.join(configs['ckpt_dir'], experiment_name), exist_ok=True)
    early_stopping_callback = EarlyStopping(
        patience=configs['patience'], 
        verbose=True, 
        path=os.path.join(configs['ckpt_dir'], experiment_name, 'best_model.pt')
    )
    print(os.path.join(configs['ckpt_dir'], experiment_name, 'best_model.pt'))

    train_mean_losses, train_loss_list = [], []
    valid_mean_losses, valid_loss_list = [], []
    valid_top1_acc_list, valid_top5_acc_list = [], []
    for i in range(configs['n_epochs']):
        train_mean_loss, train_losses, _, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, device, temperature=configs['temperature'], mode='Train', verbose=True)
        train_mean_losses.append(train_mean_loss)
        train_loss_list.extend(train_losses)

        val_mean_loss, val_losses, val_top1_acc, val_top5_acc, _ = run_epoch(
            model, valid_loader, criterion, optimizer, device, temperature=configs['temperature'], mode='Valid', verbose=False)
        valid_mean_losses.append(val_mean_loss)
        valid_loss_list.extend(val_losses)
        valid_top1_acc_list.extend(val_top1_acc)
        valid_top5_acc_list.extend(val_top5_acc)

        print(f"[Epoch {i+1}/{configs['n_epochs']}]: Train loss={train_mean_loss:.4f}, Val loss={val_mean_loss:.4f}, Val top1 acc={sum(val_top1_acc)/len(val_top1_acc):.4f}")

        # Early stopping call
        early_stopping_callback(val_mean_loss, model)
        if early_stopping_callback.early_stop:
            print("Early stopping triggered")
            break
    print(f"Min val loss: epoch={np.argsort(valid_mean_losses)[0]+1}, loss={valid_mean_losses[np.argsort(valid_mean_losses)[0]]:.4f}")
