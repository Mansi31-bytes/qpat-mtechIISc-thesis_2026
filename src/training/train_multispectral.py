import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model_multispectral import MultiSpectralUNet
from dataset_multispectral import PhantomDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Device: {DEVICE}")

# ✅ TRAIN DATA ONLY
train_dataset = PhantomDataset("dataset_zavg")
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)

model = MultiSpectralUNet(in_channels=21, out_channels=1).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

def loss_fn(pred, gt):
    return nn.MSELoss()(pred, gt) + 0.5 * nn.L1Loss()(pred, gt)

EPOCHS = 50

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for x, gt, _ in train_loader:
        x = x.to(DEVICE)
        gt = gt.unsqueeze(1).to(DEVICE)

        # noise augmentation
        x = x + torch.randn_like(x) * 0.01

        pred = model(x)

        loss = loss_fn(pred, gt)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} → Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "multispectral_model.pt")
print("\n✅ Model saved")