import torch
import torch.nn as nn

from .fcgr_encoder import FCGREncoder
from .orf_graph_encoder import ORFGraphEncoder


class ProjectionHead(nn.Module):
    """
    Projection head used only for contrastive learning.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.net(x)


class DualCLModel(nn.Module):
    """
    Dual-stream model for phage family classification.

    Evolutionary Information Stream:
        FCGR -> CNN -> h_fcgr

    Functional Information Stream:
        ORF cluster features -> GraphSAGE -> h_orf

    Fusion:
        [h_fcgr ; h_orf] -> fusion -> classifier

    Contrastive learning:
        h_fcgr -> projection head -> z_fcgr
        h_orf  -> projection head -> z_orf
    """

    def __init__(
        self,
        num_classes,
        fcgr_embedding_dim=256,
        orf_embedding_dim=256,
        fusion_dim=256,
        projection_dim=256,
        projection_hidden_dim=256,
        graph_input_dim=14126,
        graph_hidden_dim=256
    ):
        super().__init__()

        # =====================================================
        # 1. Evolutionary Information Stream
        #    FCGR + CNN
        # =====================================================

        self.fcgr_encoder = FCGREncoder(
            embedding_dim=fcgr_embedding_dim
        )

        # =====================================================
        # 2. Functional Information Stream
        #    ORF features + GraphSAGE
        # =====================================================

        self.orf_encoder = ORFGraphEncoder(
            in_channels=graph_input_dim,
            hidden_channels=graph_hidden_dim,
            embedding_dim=orf_embedding_dim
        )

        # =====================================================
        # 3. Fusion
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
        # 4. Classification
        # =====================================================

        self.classifier = nn.Linear(
            fusion_dim,
            num_classes
        )

        # =====================================================
        # 5. Projection heads
        #    ONLY used for contrastive learning
        # =====================================================

        self.fcgr_projection = ProjectionHead(
            input_dim=fcgr_embedding_dim,
            hidden_dim=projection_hidden_dim,
            output_dim=projection_dim
        )

        self.orf_projection = ProjectionHead(
            input_dim=orf_embedding_dim,
            hidden_dim=projection_hidden_dim,
            output_dim=projection_dim
        )

    def forward(
        self,
        fcgr_x,
        graph_x,
        edge_index,
        node_indices
    ):

        # =====================================================
        # Evolutionary stream
        # =====================================================

        h_fcgr = self.fcgr_encoder(
            fcgr_x
        )

        # =====================================================
        # Functional stream
        # =====================================================

        all_orf_embeddings = self.orf_encoder(
            graph_x,
            edge_index
        )

        h_orf = all_orf_embeddings[
            node_indices
        ]

        # =====================================================
        # Fusion
        # =====================================================

        fusion_input = torch.cat(
            [
                h_fcgr,
                h_orf
            ],
            dim=1
        )

        fusion_emb = self.fusion_layer(
            fusion_input
        )

        # =====================================================
        # Classification
        # =====================================================

        logits = self.classifier(
            fusion_emb
        )

        # =====================================================
        # Projection for contrastive learning
        # =====================================================

        z_fcgr = self.fcgr_projection(
            h_fcgr
        )

        z_orf = self.orf_projection(
            h_orf
        )

        return {
            "logits": logits,

            # representations used for fusion / visualization
            "h_fcgr": h_fcgr,
            "h_orf": h_orf,
            "fusion_emb": fusion_emb,

            # representations used for contrastive learning
            "z_fcgr": z_fcgr,
            "z_orf": z_orf
        }