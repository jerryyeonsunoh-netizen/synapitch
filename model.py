import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool


class TwoHeadTeamGAT_v32(nn.Module):
    def __init__(self, in_dim=11, hidden_dim=32, edge_dim=3):
        super().__init__()
        self.gat1 = GATConv(in_dim, hidden_dim, heads=2, edge_dim=edge_dim, concat=True, dropout=0.1)
        self.gat2 = GATConv(hidden_dim * 2, hidden_dim, heads=1, edge_dim=edge_dim, concat=False, dropout=0.1)
        self.att_head = nn.Sequential(nn.Linear(hidden_dim * 2, 24), nn.ReLU(), nn.Linear(24, 1))
        self.def_head = nn.Sequential(nn.Linear(hidden_dim * 2, 24), nn.ReLU(), nn.Linear(24, 1))

    def forward(self, x, edge_index, edge_attr, batch):
        h = F.elu(self.gat1(x, edge_index, edge_attr))
        h = F.elu(self.gat2(h, edge_index, edge_attr))
        g_emb = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=1)
        return self.att_head(g_emb).view(-1), self.def_head(g_emb).view(-1)


def load_ensemble(weights_path: str, device: str = "cpu"):
    state_dicts = torch.load(weights_path, map_location=device, weights_only=True)
    models = []
    for sd in state_dicts:
        net = TwoHeadTeamGAT_v32().to(device)
        net.load_state_dict(sd)
        net.eval()
        models.append(net)
    return models
