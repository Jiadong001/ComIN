import os
import datetime
import torch

from tokenizer import load_vocab_from_json, AtomTokenizer
from data_utils import process_pairdata, pairdata_loader
from model import SimCLREGNN
from utils import read_pkl, setup_seed, get_configs
from train import run_epoch


DATASET_PKLNAMES = {
    'Test': 'test.pkl',
    'Test_2': 'test_2.pkl',
    'Test-relax': 'relax_test.pkl',
    'Test_2-relax': 'relax_test_2.pkl',
    'Test-esmfold': 'esmfold_test.pkl',
    'Test_2-esmfold': 'esmfold_test_2.pkl',
}

if __name__ == "__main__":
    configs = get_configs()
    print(f"======{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}======")
    print(f"Configs: {configs}")

    print(">>> Load atom tokenizer")
    vocab_counter = load_vocab_from_json(configs['vocab_path'])
    tokenizer = AtomTokenizer(vocab_counter, top_k=configs['vocab_size'])
    vocab_size = tokenizer.vocab_size()

    print(">>> Load model")
    print(f"Model checkpoint is loaded from:", configs['ckpt_path'], sep='\n')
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
        noise_std=0.0
    )
    model.load_state_dict(torch.load(configs['ckpt_path'], map_location='cpu'))
    device = torch.device(configs['device'] if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = torch.nn.CrossEntropyLoss()

    print(">>> Start testing...")
    for testset in configs['testsets']:
        if testset not in DATASET_PKLNAMES.keys():
            raise ValueError(f"Unknown test set: {testset}")
    
        test_items = read_pkl(configs['pkl_dir'], DATASET_PKLNAMES[testset])
        test_data_list = process_pairdata(test_items, tokenizer, vocab_size, 
                                        interaction_types=configs['interaction_types'])
        print(f"Testing on {testset} ({configs['interaction_types']}): {len(test_data_list)}")

        for bs in configs['batch_size']:
            print(f">>>>>> batch size = {bs}")
            
            setup_seed(configs['seed']+1)
            test_loader = pairdata_loader(test_data_list, 
                                        fix_batchsize=True, batch_size=bs, 
                                        drop_last=True, shuffle=True)
            print(f"Test data loader: {len(test_loader)}")

            top1_accs, aurocs, auprcs = [], [], []
            for i in range(configs['n_evals']):
                test_mean_loss, test_losses, test_top1_acc, test_top5_acc, test_metrics = run_epoch(
                    model, test_loader, device, criterion, 
                    temperature=1, 
                    topk=configs['acc_topk'], 
                    mode=testset, verbose=False,
                    results_dir=configs['results_dir'] if 'results_dir' in configs.keys() else None, 
                    i_eval=i
                )
                print(test_mean_loss, sum(test_top1_acc)/len(test_top1_acc), sum(test_top5_acc)/len(test_top5_acc), len(test_top1_acc))
                top1_accs.append(sum(test_top1_acc)/len(test_top1_acc))
                aurocs.append(test_metrics['auroc'] if test_metrics['auroc'] != None else 0.0)
                auprcs.append(test_metrics['auprc'] if test_metrics['auprc'] != None else 0.0)
            
            print("Average ACC/AUROC/AUPRC: {:.2f}/{:.4f}/{:.4f}\n\n".format(
                sum(top1_accs)/len(top1_accs), sum(aurocs)/len(aurocs), sum(auprcs)/len(auprcs)))
