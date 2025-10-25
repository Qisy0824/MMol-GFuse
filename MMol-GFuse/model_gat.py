import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn as dglnn
from mlp import MLP

class GATWithRDKitGating(nn.Module):
    def __init__(self, in_feats, edge_feats, bert_feats, chem_feats,
                 n_hidden, n_classes, n_layers, num_heads, activation, dropout):
        super(GATWithRDKitGating, self).__init__()
        self.activation = activation
        self.dropout = nn.Dropout(dropout)
        self.num_heads = num_heads
        self.n_hidden = n_hidden

        # ===== 多层 GATConv =====
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(
            dglnn.GATConv(
                in_feats=in_feats,
                out_feats=n_hidden,
                num_heads=num_heads,
                feat_drop=dropout,
                attn_drop=dropout,
                activation=activation,
                allow_zero_in_degree=True
            )
        )
        for _ in range(n_layers - 1):
            self.gat_layers.append(
                dglnn.GATConv(
                    in_feats=n_hidden * num_heads,
                    out_feats=n_hidden,
                    num_heads=num_heads,
                    feat_drop=dropout,
                    attn_drop=dropout,
                    activation=activation,
                    allow_zero_in_degree=True
                )
            )

        # ===== 投影层（降维/转换维度） =====
        self.gat_proj = nn.Linear(n_hidden * num_heads, 1024)
        self.bert_proj = nn.Linear(bert_feats, 1024)
        self.chem_proj = nn.Linear(chem_feats, 256)

        # ===== 融合门控机制 gating =====
        self.gate = nn.Linear(1024 + 1024, 1024)

        # ===== 分类器 MLP（输入: 1024  + 256 = 1280） =====
        self.classifier = MLP(in_dim=1280, out_dim=n_classes)


    def forward(self, g, node_feats, edge_feats, bert_feats, chem_feats):
        h = node_feats
        for layer in self.gat_layers:
            h = layer(g, h)
            h = h.flatten(1)  # 多头展开
            h = self.activation(h)
            h = self.dropout(h)

        g.ndata['h'] = h
        g_repr = dgl.readout_nodes(g, 'h', op='mean')
        g_repr = F.relu(self.gat_proj(g_repr))

        b_repr = F.relu(self.bert_proj(bert_feats))
        c_repr = F.relu(self.chem_proj(chem_feats))

        # Gating 融合 GNN 与 BERT 表征
        gate_weight = torch.sigmoid(self.gate(torch.cat([g_repr, b_repr], dim=1)))
        fused = gate_weight * g_repr + (1 - gate_weight) * b_repr

        return self.classifier(torch.cat([fused, c_repr], dim=1))