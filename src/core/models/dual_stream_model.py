import torch
import torch.nn as nn
import torch.nn.functional as F

from .fcgr_encoder import FCGREncoder
from .orf_graph_encoder import ORFGraphEncoder


class DualStreamModel(nn.Module):

    def __init__(
        self,
        num_classes,
        fcgr_embedding_dim=256,
        orf_embedding_dim=256,
        fusion_dim=256,
        graph_input_dim=14126,
        graph_hidden_dim=256
    ):
        super().__init__()

        # =====================================================
        # FCGR Encoder
        # =====================================================
        self.fcgr_encoder = FCGREncoder(
            embedding_dim=fcgr_embedding_dim
        )

        # =====================================================
        # ORF Graph Encoder
        # =====================================================
        self.orf_encoder = ORFGraphEncoder(
            in_channels=graph_input_dim,
            hidden_channels=graph_hidden_dim,
            embedding_dim=orf_embedding_dim
        )

        # =====================================================
        # Fusion Layer
        # =====================================================
        self.fusion_layer = nn.Sequential(

            nn.Linear(
                fcgr_embedding_dim + orf_embedding_dim,
                fusion_dim
            ),

            nn.ReLU(),

            nn.Dropout(0.5)
        )

        # =====================================================
        # Classifier
        # =====================================================
        self.classifier = nn.Linear(
            fusion_dim,
            num_classes
        )

    def forward(
        self,
        fcgr_x,
        graph_x,
        edge_index,
        node_indices
    ):

        # =====================================================
        # FCGR stream
        # =====================================================
        fcgr_emb = self.fcgr_encoder(
            fcgr_x
        )

        # =====================================================
        # ORF graph stream
        # =====================================================
        all_graph_emb = self.orf_encoder(
            graph_x,
            edge_index
        )

        orf_emb = all_graph_emb[
            node_indices
        ]

        # =====================================================
        # Fusion
        # =====================================================
        fusion_emb = torch.cat(
            [fcgr_emb, orf_emb],
            dim=1
        )

        fusion_emb = self.fusion_layer(
            fusion_emb
        )

        # =====================================================
        # Classification
        # =====================================================
        logits = self.classifier(
            fusion_emb
        )

        return {
            "logits": logits,
            "fcgr_emb": fcgr_emb,
            "orf_emb": orf_emb,
            "fusion_emb": fusion_emb
        }