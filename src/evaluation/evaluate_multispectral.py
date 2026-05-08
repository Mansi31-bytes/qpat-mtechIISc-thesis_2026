import torch
import numpy as np
from dataset_multispectral import PhantomDataset
from model_multispectral import MultiSpectralUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ✅ TEST DATA ONLY
test_dataset = PhantomDataset("dataset_test")

model = MultiSpectralUNet().to(DEVICE)
model.load_state_dict(torch.load("multispectral_model.pt", map_location=DEVICE))
model.eval()

def tta_predict(x):
    preds = []
    for shift in [-5, 0, 5]:
        x_shift = torch.roll(x, shifts=shift, dims=2)
        preds.append(model(x_shift))
    return torch.mean(torch.stack(preds), dim=0)

print("\n📊 TEST RESULTS\n")

for i in range(len(test_dataset)):
    x, gt, seg = test_dataset[i]

    x = x.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = tta_predict(x)[0, 0].cpu().numpy()

    gt = gt.numpy()
    seg = seg.numpy()

    # ✅ stable inclusion estimate
    vals = pred[seg == 2]
    vals = np.sort(vals)
    trimmed = vals[int(0.1*len(vals)):int(0.9*len(vals))]
    pred_inc = trimmed.mean()

    gt_inc = gt[seg == 2].mean()

    rel_err = abs(pred_inc - gt_inc) / gt_inc * 100

    print(f"Phantom {i}: GT={gt_inc:.3f}, Pred={pred_inc:.3f}, Error={rel_err:.2f}%")