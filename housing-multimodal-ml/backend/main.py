import torch
from fastapi import FastAPI, UploadFile, Form
from PIL import Image
import torchvision.transforms as transforms
import pandas as pd
import io

from model import MultimodalModel

app = FastAPI()

model = MultimodalModel(tabular_dim=4)
model.load_state_dict(torch.load("saved_model.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

@app.post("/predict")
async def predict(
    image: UploadFile,
    bedrooms: int = Form(...),
    bathrooms: int = Form(...),
    sqft: float = Form(...),
    location_score: float = Form(...)
):

    img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    img = transform(img).unsqueeze(0)

    tab = torch.tensor([[bedrooms, bathrooms, sqft, location_score]], dtype=torch.float32)

    with torch.no_grad():
        price = model(img, tab)

    return {"predicted_price": float(price.item())}