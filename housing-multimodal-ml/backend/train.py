import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from model import MultimodalModel
from utils import HousingDataset

device = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv("dataset/data.csv")

dataset = HousingDataset(df)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

model = MultimodalModel(tabular_dim=dataset.tabular_dim).to(device)

criterion = nn.L1Loss()  # MAE
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(10):
    total_loss = 0

    for img, tab, price in loader:
        img, tab, price = img.to(device), tab.to(device), price.to(device)

        pred = model(img, tab)
        loss = criterion(pred.squeeze(), price)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader)}")

torch.save(model.state_dict(), "saved_model.pth")