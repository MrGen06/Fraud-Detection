import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GNN(nn.Module):
    """Two-layer GraphSAGE classifier with LayerNorm regularization."""

    def __init__(self, in_channels, hidden_channels=64, out_channels=2, dropout=0.3):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.norm1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x
