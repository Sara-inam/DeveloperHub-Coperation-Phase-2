import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import torchvision.transforms as transforms

class HousingDataset(Dataset):
    def __init__(self, df):
        self.df = df

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

        self.tabular_cols = ["bedrooms", "bathrooms", "sqft", "location_score"]
        self.tabular_dim = len(self.tabular_cols)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img = Image.open(row["image_path"]).convert("RGB")
        img = self.transform(img)

        tab = torch.tensor(row[self.tabular_cols].values, dtype=torch.float32)
        price = torch.tensor(row["price"], dtype=torch.float32)

        return img, tab, price