"""
- Loss function
- Evaludation metrics
- Data agumentation methods
- Training & evaluation step
"""
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, auc, precision_recall_curve

try: # for notebooks/.ipynb import
    from .early_stopping import EarlyStopping
    from .tokenizer import load_vocab_from_json, AtomTokenizer
    from .data_utils import process_pairdata, pairdata_loader
    from .model import SimCLREGNN
    from .utils import read_pkl, setup_seed, get_configs
except:
    from early_stopping import EarlyStopping
    from tokenizer import load_vocab_from_json, AtomTokenizer
    from data_utils import process_pairdata, pairdata_loader
    from model import SimCLREGNN
    from utils import read_pkl, setup_seed, get_configs


# Loss (https://github.com/sthalles/SimCLR/blob/master/simclr.py)
def InfoNCE(p1, p2, device, temperature=0.07):
    assert p1.shape == p2.shape, "Feature dimensions must match."

    batch_size = p1.shape[0]
    # labels = torch.cat([torch.arange(batch_size) for i in range(n_views)], dim=0) # n_views: multi-view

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


# Metrics for evaluation
def evaluation_metrics(output, target, topk=[1,], compute_auc=True):
    """
    Compute top-k accuracy, AUROC, and AUPRC.
    
    Args:
        output: Tensor of shape [N, C], raw logits or probabilities.
        target: Tensor of shape [N], ground-truth labels (int).
        topk: list of top-k values for accuracy.
        compute_auc: whether to compute AUROC or AUPRC.
    
    Returns:
        A dictionary with top-k accuracy, AUROC, and AUPRC.
    """
    metrics = {}

    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        num_classes = output.size(1)

        # Compute Top-k accuracy
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()  # shape [maxk, N]
        correct = pred.eq(target.view(1, -1).expand_as(pred))  # shape [maxk, N]

        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            acc = correct_k.mul_(100.0 / batch_size).item()
            metrics[f'top{k}_acc'] = acc

        # Compute AUROC and AUPRC if applicable
        if compute_auc and (num_classes==2):
            try:
                y_true = target.cpu().numpy()
                y_score = output.cpu().numpy()
                # print(y_true, y_score)

                # y_score_binary = y_score[:, 1]  # Prob for class 1
                y_score_binary = np.concatenate((y_score[:, 0], y_score[:, 1]), axis=0)
                y_true = np.concatenate(((1+y_true)%2, y_true), axis=0)

                metrics['auroc'] = roc_auc_score(y_true, y_score_binary)

                metrics['auprc'] = average_precision_score(y_true, y_score_binary)
                # precision, recall, _ = precision_recall_curve(y_true, y_score_binary)
                # metrics['auprc']  = auc(recall, precision)
            except Exception as e:
                print(f"[Warning] AUROC/AUPRC computation failed: {e}")
                metrics['auroc'] = None
                metrics['auprc'] = None
        else:
            metrics['auroc'] = None
            metrics['auprc'] = None

        return metrics


# Data agumentation methods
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

def mask_node_features(atom_ids, mask_token_id, mask_prob=0.1):
    """
    Randomly masks atom types in the input tensor with a specified mask token ID.
    Args:
        atom_ids (Tensor): Tensor of shape [N], representing atom types.
        mask_prob (float): Probability of masking each atom type (default: 0.1).
        mask_token_id (int): The ID to use for the masked token (e.g., <mask>).
    Returns:
        Tensor: A new tensor of shape [N] with some atom types replaced by the mask token ID.
    """
    mask = torch.rand(atom_ids.size(0)) < mask_prob     # uniformly distributed on [0,1)
    atom_ids_aug = atom_ids.clone()
    atom_ids_aug[mask] = mask_token_id
    return atom_ids_aug


# Training & evaluation step
def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None,
              keep_ratio=1.0, noise_std=0.0,
              temperature=0.07, topk=[1, 5], mode='Train', verbose=True, results_dir=None, i_eval=0):

    assert mode in ['Train', 'Valid', 
                    'Test', 'External',
                    'Test-relax', 'External-relax', 
                    'Test-esmfold', 'External-esmfold'], f"Invalid mode: {mode}"
    model.train() if mode == 'Train' else model.eval()

    max_grad_norm = 10.0
    max_p_norm = 100.0

    i_step = 0
    natoms, nbatches = [], []
    losses = []
    top1_accs, top5_accs = [], []
    val_logits, val_labels = [], []
    val_metrics = {}
    for batch in tqdm(loader, mode):
        i_step += 1
        natoms.append(max(batch.z_rec.shape[0], batch.z_lig.shape[0]))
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
                        keep_ratio=keep_ratio
                        )
                    pos_lig_aug, z_lig_aug, z_lig_batch_aug = crop_subgraph(
                        batch.pos_lig, 
                        batch.z_lig, 
                        batch.z_lig_batch, 
                        keep_ratio=keep_ratio
                        )
                    assert (z_rec_batch_aug.unique() == batch.z_rec_batch.unique()).all()
                    assert (z_lig_batch_aug.unique() == batch.z_lig_batch.unique()).all()

                    p1, p2, z1, z2 = model(
                        z_rec_aug, pos_rec_aug, z_rec_batch_aug,
                        z_lig_aug, pos_lig_aug, z_lig_batch_aug,
                    )
                    ### Mask atom types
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
                logits, labels = InfoNCE(p1, p2, device, temperature=temperature)
                loss = criterion(logits, labels)

                # Check loss
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"[Warning] Skipping batch with invalid loss: {batch}")
                    continue
                losses.append(loss.item())

                # Update model parameters
                optimizer.zero_grad()
                loss.backward()

                ## Gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm, norm_type=2.0)
                if verbose and (grad_norm > max_grad_norm):
                    if os.path.exists('./logs'):
                        with open('./logs/grad_clip.log', 'a+') as f:
                            f.write(f"[Gradient Clipping] Step-{i_step} norm before clip: {grad_norm:.2f}\n")
                
                optimizer.step()
            else:
                with torch.no_grad():
                    ### Perturb atom coordinates
                    # pos_rec_aug = perturb_coords(batch.pos_rec, noise_std=noise_std)
                    # pos_lig_aug = perturb_coords(batch.pos_lig, noise_std=noise_std)
                    # assert pos_rec_aug.shape == batch.pos_rec.shape
                    # p1, p2, z1, z2 = model(
                    #     batch.z_rec, pos_rec_aug, batch.z_rec_batch,
                    #     batch.z_lig, pos_lig_aug, batch.z_lig_batch,
                    # )

                    p1, p2, z1, z2 = model(
                        batch.z_rec, batch.pos_rec, batch.z_rec_batch,
                        batch.z_lig, batch.pos_lig, batch.z_lig_batch,
                    )
                    
                    p2 = p2.flip(dims=[-1]) #! reverse
                    logits, labels = InfoNCE(p1, p2, device, temperature=temperature)
                    loss = criterion(logits, labels)

                    # Check loss
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"[Warning] Skipping batch with invalid loss: {batch}")
                        continue
                    losses.append(loss.item())

                    # Calculate accuracy
                    metrics = evaluation_metrics(logits, labels, topk=topk, compute_auc=False)
                    top1_accs.append(metrics.get('top1_acc', 0))
                    top5_accs.append(metrics.get('top5_acc', 0))
                    
                    # Collect logits and labels for evaluation of all samples in one epoch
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
        val_metrics = evaluation_metrics(val_logits, val_labels, topk=topk, compute_auc=True)
        print(val_metrics)

        # Save results for plotting AUC curves
        if (results_dir is not None) and (val_logits.size(1) == 2):
            os.makedirs(results_dir, exist_ok=True)

            y_true = val_labels.cpu().numpy()
            y_score = val_logits.cpu().numpy()
            y_score = np.concatenate((y_score[:, 0], y_score[:, 1]), axis=0)
            y_true = np.concatenate(((1+y_true)%2, y_true), axis=0)

            result_df = pd.DataFrame([y_score, y_true], index=['score', 'label']).T
            result_df['score'] = result_df['score'].astype('float').round(8)
            result_df['label'] = result_df['label'].astype('int')
            result_df.to_csv(os.path.join(results_dir, f'{mode}_{i_eval}.csv'), index=False)
    else:
        if scheduler is not None:
            scheduler.step()
        val_metrics = None
    
    if verbose:
        print(f"max batch_size: {max(nbatches)}", end='|')
        print(f"max atoms: {max(natoms)}", end='|')
        print(f"number of samples: {sum(nbatches)}", end='|')
        print(f"min loss: {min(losses):.4f}")

    return sum(losses)/len(losses), losses, top1_accs, top5_accs, val_metrics


if __name__ == "__main__":
    configs = get_configs()
    print(configs)
    experiment_name = "{}_{}layers_{}dim_{}hidden_{}neighbors/lr{}_bs{}_noise{}_ratio{}".format(
        configs['egnn_type'], configs['n_layers'], configs['n_output_dim'], configs['n_hidden_dim'], configs['max_num_neighbors'],
        configs['lr'], configs['batch_size'], configs['noise_std'], configs['keep_ratio']
    )
    print(f"Experiment name: {experiment_name}")

    print("\n>>> Load atom tokenizer")
    vocab_counter = load_vocab_from_json(configs['vocab_path'])
    tokenizer = AtomTokenizer(vocab_counter, top_k=configs['vocab_size'])
    vocab_size = tokenizer.vocab_size()

    print("\n>>> Process data")
    train_items = read_pkl(configs['pkl_dir'], 'train.pkl')
    train_data_list = process_pairdata(train_items, tokenizer, vocab_size, 
                                       interaction_types=configs['interaction_types'])
    print(f"Train data: {len(train_data_list)}")
    print(train_data_list[:5])

    valid_items = read_pkl(configs['pkl_dir'], 'valid.pkl')
    valid_data_list = process_pairdata(valid_items, tokenizer, vocab_size, 
                                       interaction_types=configs['interaction_types'])
    print(f"Valid data: {len(valid_data_list)}")

    print("\n>>> Load data loader")
    setup_seed(configs['seed'])
    train_loader = pairdata_loader(train_data_list, 
                                   fix_batchsize=True, batch_size=configs['batch_size'], 
                                   drop_last=True, shuffle=True)
    print(f"Train dataloader: {len(train_loader)}")

    valid_loader = pairdata_loader(valid_data_list, 
                                   fix_batchsize=True, batch_size=configs['batch_size'], 
                                   drop_last=True, shuffle=True)
    print(f"Valid dataloader: {len(valid_loader)}")

    print("\n>>> Load model")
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
    print("Model checkpoint will be saved in: ", 
          os.path.join(configs['ckpt_dir'], experiment_name, 'best_model.pt'),
          sep='\n')

    print("\n>>> Training...")
    train_mean_losses, train_loss_list = [], []
    valid_mean_losses, valid_loss_list = [], []
    valid_top1_acc_list, valid_top5_acc_list = [], []
    for i in range(configs['n_epochs']):
        print(f"[Epoch {i+1}/{configs['n_epochs']}]: ")
        
        train_mean_loss, train_losses, _, _, _ = run_epoch(
            model, train_loader, device, criterion, optimizer=optimizer, 
            keep_ratio=configs['keep_ratio'],
            temperature=configs['temperature'], 
            mode='Train', verbose=True
        )
        train_mean_losses.append(train_mean_loss)
        train_loss_list.extend(train_losses)

        val_mean_loss, val_losses, val_top1_acc, val_top5_acc, _ = run_epoch(
            model, valid_loader, device, criterion,
            temperature=configs['temperature'], 
            mode='Valid', verbose=False
        )
        valid_mean_losses.append(val_mean_loss)
        valid_loss_list.extend(val_losses)
        valid_top1_acc_list.extend(val_top1_acc)
        valid_top5_acc_list.extend(val_top5_acc)

        print(f"Train loss={train_mean_loss:.4f}, Val loss={val_mean_loss:.4f}, Val top1 acc={sum(val_top1_acc)/len(val_top1_acc):.4f}")

        # Early stopping call
        early_stopping_callback(val_mean_loss, model)
        if early_stopping_callback.early_stop:
            print("Early stopping triggered")
            break

    print(f"Min val loss: epoch={np.argsort(valid_mean_losses)[0]+1}, loss={valid_mean_losses[np.argsort(valid_mean_losses)[0]]:.4f}")
