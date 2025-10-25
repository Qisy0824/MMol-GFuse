import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn as dglnn
from mlp import MLP

class GINWithRDKit(nn.Module):
    def __init__(
        self,
        in_feats,     # RDKit原子特征维度(6)
        bert_feats,   # BERT向量维度(768)
        chem_feats,   # 化学特征维度(6) [也可固定写6]
        n_hidden,
        n_classes,    # 新增: 下游输出维度(2=分类,1=回归)
        n_layers,
        activation,
        dropout
    ):
        super(GINWithRDKit, self).__init__()
        self.activation = activation
        self.dropout = nn.Dropout(dropout)

        # ===== GIN层 =====
        self.gin_layers = nn.ModuleList()
        # 第1个GINConv
        self.gin_layers.append(
            dglnn.GINConv(
                nn.Sequential(
                    nn.Linear(in_feats, n_hidden),
                    nn.ReLU(),
                    nn.Linear(n_hidden, n_hidden)
                ),
                'sum'  # aggregator
            )
        )
        # 余下 n_layers-1 个
        for _ in range(n_layers - 1):
            self.gin_layers.append(
                dglnn.GINConv(
                    nn.Sequential(
                        nn.Linear(n_hidden, n_hidden),
                        nn.ReLU(),
                        nn.Linear(n_hidden, n_hidden)
                    ),
                    'sum'
                )
            )

        # ===== 处理 BERT 和 chem 特征 =====
        self.bert_proj = nn.Linear(bert_feats, n_hidden)
        self.chem_proj = nn.Linear(chem_feats, n_hidden)

        # ===== 最终分类器 / 回归器 =====
        #   这里 MLP 的 out_dim = n_classes
        #   如果 n_classes=2 => 二分类
        #   如果 n_classes=1 => 回归
        self.classifier = MLP(
            in_dim=n_hidden * 3,
            hidden_dim=128,
            out_dim=n_classes
        )

    def forward(self, g, node_feats, bert_feats, chem_feats):
        # ----- 1. GIN -----
        h = node_feats
        for layer in self.gin_layers:
            h = layer(g, h)
            h = self.activation(h)
            h = self.dropout(h)
        g.ndata['h'] = h
        g_repr = dgl.readout_nodes(g, 'h', op='mean')

        # ----- 2. BERT + chem feats -----
        b_repr = F.relu(self.bert_proj(bert_feats))
        c_repr = F.relu(self.chem_proj(chem_feats))

        # ----- 3. concat & classifier -----
        combined = torch.cat([g_repr, b_repr, c_repr], dim=1)
        out = self.classifier(combined)
        return out
