import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import SAGEConv


# ======================================================
# ORF Graph Encoder
# ======================================================
class ORFGraphEncoder(nn.Module):

    def __init__(
        self,
        in_channels,
        hidden_channels=256,
        embedding_dim=256,
        dropout=0.5
    ):

        super().__init__()

        self.conv1 = SAGEConv(
            in_channels,
            hidden_channels
        )

        self.conv2 = SAGEConv(
            hidden_channels,
            hidden_channels
        )

        # embedding layer
        self.embedding_layer = nn.Linear(
            hidden_channels,
            embedding_dim
        )

        self.dropout = dropout

    def forward(
        self,
        x,
        edge_index
    ):

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        x = self.conv2(
            x,
            edge_index
        )

        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training
        )

        embedding = self.embedding_layer(x)

        return embedding


# ======================================================
# ORF Classifier
# ======================================================
class ORFClassifier(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_classes
    ):

        super().__init__()

        self.fc = nn.Linear(
            embedding_dim,
            num_classes
        )

    def forward(self, x):

        logits = self.fc(x)

        return logits


# ======================================================
# Full ORF Graph Model
# ======================================================
class ORFGraphModel(nn.Module):

    def __init__(
        self,
        in_channels,
        num_classes,
        hidden_channels=256,
        embedding_dim=256
    ):

        super().__init__()

        self.encoder = ORFGraphEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            embedding_dim=embedding_dim
        )

        self.classifier = ORFClassifier(
            embedding_dim=embedding_dim,
            num_classes=num_classes
        )

    def forward(
        self,
        x,
        edge_index
    ):

        embedding = self.encoder(
            x,
            edge_index
        )

        logits = self.classifier(
            embedding
        )

        return logits

    # ==================================================
    # 获取embedding
    # ==================================================
    def get_embedding(
        self,
        x,
        edge_index
    ):

        embedding = self.encoder(
            x,
            edge_index
        )

        return embedding