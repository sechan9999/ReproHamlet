"""Scaled HaMLET reproduction: TB-suggestive vs normal CXR.
Paper: EfficientNetV2M @600px, Adam 1e-4, batch 12, early stop on val AUC.
Here: tf_efficientnetv2_b0 @384px on CPU, Shenzhen train/val/test, Montgomery external test.
"""
import os, time, json, glob, random
import numpy as np, pandas as pd, torch, timm
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import torchvision.transforms.v2 as T

SEED, IMG, BS = 2022, 384, 12
torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
torch.set_num_threads(2)
D = os.environ.get("DATA_DIR", "data"); OUT = os.environ.get("OUT_DIR", "out"); os.makedirs(OUT, exist_ok=True)

def frame(sub):
    fs = sorted(glob.glob(f"{D}/{sub}/*.png"))
    return pd.DataFrame({"path": fs, "y": [int(f.endswith("_1.png")) for f in fs], "src": sub})

# Step 1: splits (one image per patient in Shenzhen, so image split = patient split)
sz = frame("shenzhen")
tr, rest = train_test_split(sz, test_size=0.30, stratify=sz.y, random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=rest.y, random_state=SEED)
mc = frame("montgomery")
for n, d in [("train", tr), ("val", va), ("test", te), ("montgomery", mc)]:
    d.assign(split=n).to_csv(f"{OUT}/split_{n}.csv", index=False)
print({n: (len(d), int(d.y.sum())) for n, d in [("train", tr), ("val", va), ("test", te), ("mont", mc)]}, flush=True)

# Step 2: model (timm port of TF EfficientNetV2-B0 ImageNet weights)
model = timm.create_model("tf_efficientnetv2_b0.in1k", pretrained=True, num_classes=1, drop_rate=0.5)
cfg = timm.data.resolve_data_config({}, model=model)
norm = T.Normalize(cfg["mean"], cfg["std"])

# Step 3: transforms (HaMLET-like: contrast, brightness, flip, scale; no hue/saturation on grayscale)
aug = T.Compose([T.RandomAffine(degrees=0, scale=(0.7, 1.3)), T.ColorJitter(brightness=0.5, contrast=(0.35, 1.35)),
                 T.RandomHorizontalFlip()])
def load(p, train):
    im = Image.open(p).convert("L").resize((IMG, IMG))
    x = T.functional.to_dtype(T.functional.to_image(im), torch.float32, scale=True).repeat(3, 1, 1)
    if train: x = aug(x)
    return norm(x)

def batches(df, train):
    idx = np.random.permutation(len(df)) if train else np.arange(len(df))
    for i in range(0, len(idx), BS):
        sub = df.iloc[idx[i:i + BS]]
        yield torch.stack([load(p, train) for p in sub.path]), torch.tensor(sub.y.values, dtype=torch.float32)

@torch.no_grad()
def predict(df):
    model.eval(); out = []
    for x, _ in batches(df, False): out.append(torch.sigmoid(model(x)).squeeze(1))
    return torch.cat(out).numpy()

def run_epochs(n, lr, trainable_all, tag, patience=2):
    for p in model.parameters(): p.requires_grad = trainable_all
    for p in model.get_classifier().parameters(): p.requires_grad = True
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss(); best, bad, log = -1, 0, []
    for ep in range(n):
        model.train(); t0 = time.time(); tot = 0
        for x, y in batches(tr, True):
            opt.zero_grad(); loss = lossf(model(x).squeeze(1), y); loss.backward(); opt.step(); tot += loss.item() * len(y)
        auc = roc_auc_score(va.y, predict(va))
        log.append({"stage": tag, "epoch": ep + 1, "train_loss": tot / len(tr), "val_auc": auc, "sec": time.time() - t0})
        print(log[-1], flush=True)
        if auc > best: best, bad = auc, 0; torch.save(model.state_dict(), f"{OUT}/best.pt")
        else:
            bad += 1
            if bad >= patience: break   # paper: stop when val AUC starts to fall
    model.load_state_dict(torch.load(f"{OUT}/best.pt"))
    return log

# Step 4: frozen backbone (HaMLET default effnet_trainable=False), then full fine-tune (paper)
log = run_epochs(3, 1e-3, False, "frozen", patience=3)
log += run_epochs(int(os.environ.get("EPOCHS", 10)), 1e-4, True, "finetune", patience=int(os.environ.get("PATIENCE", 2)))
pd.DataFrame(log).to_csv(f"{OUT}/train_log.csv", index=False)

# Step 5: predictions for evaluation
for n, d in [("val", va), ("test", te), ("montgomery", mc)]:
    d.assign(prob=predict(d)).to_csv(f"{OUT}/pred_{n}.csv", index=False)
print("DONE", flush=True)
