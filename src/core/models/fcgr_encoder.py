"""
FCGR Encoder
用于：
1. 单流 FCGR-CNN 分类
2. 双流融合模型
3. 对比学习

输出：
- embedding
- classification logits
"""

import torch
import torch.nn as nn


# =========================================================
# FCGR Encoder
# =========================================================
class FCGREncoder(nn.Module):

    def __init__(self, embedding_dim=256):

        super().__init__()

        self.features = nn.Sequential(

            # =====================================================
            # Block 1
            # =====================================================
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels=32,
                out_channels=32,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            nn.Dropout2d(0.1),

            # =====================================================
            # Block 2
            # =====================================================
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            nn.Dropout2d(0.2),

            # =====================================================
            # Block 3
            # =====================================================
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),

            nn.Dropout2d(0.3),

            # =====================================================
            # GAP
            # =====================================================
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # =========================================================
        # Embedding Layer
        # =========================================================
        self.embedding_layer = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                in_features=128,
                out_features=embedding_dim
            ),

            nn.ReLU(inplace=True),

            nn.Dropout(0.5)
        )

    def forward(self, x):

        x = self.features(x)

        embedding = self.embedding_layer(x)

        return embedding


# =========================================================
# FCGR Classifier
# =========================================================
class FCGRClassifier(nn.Module):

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


# =========================================================
# Full FCGR Model
# =========================================================
class FCGRModel(nn.Module):

    def __init__(
        self,
        num_classes,
        embedding_dim=256
    ):

        super().__init__()

        self.encoder = FCGREncoder(
            embedding_dim=embedding_dim
        )

        self.classifier = FCGRClassifier(
            embedding_dim=embedding_dim,
            num_classes=num_classes
        )

    def forward(self, x):

        embedding = self.encoder(x)

        logits = self.classifier(
            embedding
        )

        return logits

    # =====================================================
    # 获取 embedding
    # =====================================================
    def get_embedding(self, x):

        embedding = self.encoder(x)

        return embedding