import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Prototype Intra-stream Contrastive Loss
# =========================================================
class PrototypeContrastiveLoss(nn.Module):

    def __init__(self, temperature=0.1):
        super().__init__()

        self.temperature = temperature

    def forward(self, embeddings, labels):

        device = embeddings.device

        labels_unique = torch.unique(labels)

        prototypes = []

        prototype_labels = []

        # -------------------------------------------------
        # compute class prototypes
        # -------------------------------------------------
        for c in labels_unique:

            mask = labels == c

            proto = embeddings[mask].mean(dim=0)

            proto = F.normalize(proto, dim=0)

            prototypes.append(proto)

            prototype_labels.append(c)

        prototypes = torch.stack(prototypes)

        prototype_labels = torch.tensor(
            prototype_labels,
            device=device
        )

        # -------------------------------------------------
        # normalize embeddings
        # -------------------------------------------------
        embeddings = F.normalize(embeddings, dim=1)

        # -------------------------------------------------
        # similarity matrix
        # -------------------------------------------------
        logits = torch.matmul(
            embeddings,
            prototypes.T
        ) / self.temperature

        # -------------------------------------------------
        # target
        # -------------------------------------------------
        targets = []

        for y in labels:

            idx = (prototype_labels == y).nonzero(
                as_tuple=True
            )[0][0]

            targets.append(idx)

        targets = torch.tensor(
            targets,
            device=device
        )

        loss = F.cross_entropy(
            logits,
            targets
        )

        return loss


# =========================================================
# Cross-stream Contrastive Loss
# =========================================================
class CrossStreamContrastiveLoss(nn.Module):

    def __init__(self, temperature=0.1):
        super().__init__()

        self.temperature = temperature

    def forward(self, emb_g, emb_o):

        batch_size = emb_g.shape[0]

        emb_g = F.normalize(emb_g, dim=1)

        emb_o = F.normalize(emb_o, dim=1)

        logits = torch.matmul(
            emb_g,
            emb_o.T
        ) / self.temperature

        labels = torch.arange(
            batch_size,
            device=emb_g.device
        )

        loss_g2o = F.cross_entropy(
            logits,
            labels
        )

        loss_o2g = F.cross_entropy(
            logits.T,
            labels
        )

        loss = (
            loss_g2o +
            loss_o2g
        ) / 2

        return loss