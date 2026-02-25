import torch
import torch.nn as nn

try: # for notebooks/.ipynb import
    from .pyg_visnet_modified import ViSNet
except:
    from pyg_visnet_modified import ViSNet


class SimCLREGNN(nn.Module):
    """
    Build a SimCLR model with Equivariant GNN as encoder.
    """
    def __init__(self, 
        # for VisNet
        lmax:int=1,
        num_heads:int=8,
        num_layers:int=6,
        hidden_channels:int=128,
        output_channels:int=32,
        num_rbf:int=32,
        max_z:int=100,
        cutoff:int=5,
        max_num_neighbors:int=32,
        # for training
        noise_std:float=0.
        ):
        super(SimCLREGNN, self).__init__()

        self.noise_std = noise_std

        self.encoder = ViSNet(
            lmax=lmax,
            num_heads=num_heads,
            num_layers=num_layers,
            hidden_channels=hidden_channels,
            output_channels=output_channels,
            num_rbf=num_rbf, # dim of edge_attr
            trainable_rbf=False,
            max_z=max_z, # atom vocab size
            cutoff=cutoff,
            max_num_neighbors=max_num_neighbors,
            vertex=False, # Whether to use vertex geometric features (VIS_MP or VIS_MP_Vertex)
            atomref=None,
            reduce_op='mean',
            )
        
        self.predictor = nn.Sequential(nn.Linear(output_channels, output_channels),
                                        nn.ReLU(inplace=True), # hidden layer
                                        nn.Linear(output_channels, output_channels)) # output layer
    
    def forward(self, 
                z_rec, pos_rec, z_rec_batch,
                z_lig, pos_lig, z_lig_batch
                ):
        
        if self.training and self.noise_std > 0:
            pos_rec = pos_rec + self.noise_std * torch.randn_like(pos_rec)
            pos_lig = pos_lig + self.noise_std * torch.randn_like(pos_lig)

        # compute features with encoder
        z1, _ = self.encoder(z_rec, pos_rec, z_rec_batch) # N(graph)xC
        z2, _ = self.encoder(z_lig, pos_lig, z_lig_batch) # N(graph)xC

        # predictor
        p1 = self.predictor(z1) # N(graph)xC
        p2 = self.predictor(z2) # N(graph)xC

        return p1, p2, z1, z2
    
    # Get the fingerprint for one input graph (for inference)
    def encode_single(self, z, pos, z_batch):
        # compute features with encoder
        z1, _ = self.encoder(z, pos, z_batch) # N(graph)xC

        # predictor
        p1 = self.predictor(z1) # N(graph)xC

        return p1, z1