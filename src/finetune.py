
import os
import numpy as np
import torch
from early_stopping import EarlyStopping
from tokenizer import load_vocab_from_json, AtomTokenizer
from data_utils import process_pairdata, pairdata_loader
from model import SimCLREGNN
from utils import read_pkl, setup_seed, get_configs
from train import run_epoch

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
    if os.path.exists(configs['ckpt_path']):
        model.load_state_dict(torch.load(configs['ckpt_path'], map_location='cpu'))
        print(f"Model checkpoint is loaded from:", configs['ckpt_path'], sep='\n')
    else:
        print(f"Checkpoint file not found: {configs['ckpt_path']}\nTraining from scratch.")
    device = torch.device(configs['device'] if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=configs['lr'])
    criterion = torch.nn.CrossEntropyLoss()
    # scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99, verbose=True)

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
            # scheduler=scheduler,
            keep_ratio=configs['keep_ratio'],
            temperature=configs['temperature'], 
            topk=configs['acc_topk'], 
            mode='Train', verbose=True
        )
        train_mean_losses.append(train_mean_loss)
        train_loss_list.extend(train_losses)

        val_mean_loss, val_losses, val_top1_acc, val_top5_acc, _ = run_epoch(
            model, valid_loader, device, criterion,
            temperature=configs['temperature'], 
            topk=configs['acc_topk'], 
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
