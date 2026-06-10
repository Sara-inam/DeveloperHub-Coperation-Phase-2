import torch
import torch.nn as nn
import torchvision.models as models

class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet18(pretrained=True)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.out_features = 512

    def forward(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)


class TabularEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class MultimodalModel(nn.Module):
    def __init__(self, tabular_dim):
        super().__init__()
        self.image_model = CNNEncoder()
        self.tabular_model = TabularEncoder(tabular_dim)

        self.regressor = nn.Sequential(
            nn.Linear(512 + 32, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, image, tabular):
        img_feat = self.image_model(image)
        tab_feat = self.tabular_model(tabular)

        combined = torch.cat([img_feat, tab_feat], dim=1)
        return self.regressor(combined)