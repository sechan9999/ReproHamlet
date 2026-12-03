import os, torch, timm, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, torch.nn.functional as F
from PIL import Image
import torchvision.transforms.v2 as T
m = timm.create_model("tf_efficientnetv2_b0.in1k", pretrained=False, num_classes=1)
m.load_state_dict(torch.load(os.path.join(os.environ.get("OUT_DIR", "out"), "best.pt"))); m.eval()
cfg = timm.data.resolve_data_config({}, model=m); norm = T.Normalize(cfg["mean"], cfg["std"])
acts = {}
m.conv_head.register_forward_hook(lambda mod, i, o: acts.__setitem__("a", o))
te = pd.read_csv(os.path.join(os.environ.get("OUT_DIR", "out"), "pred_test.csv")); mc = pd.read_csv(os.path.join(os.environ.get("OUT_DIR", "out"), "pred_montgomery.csv"))
picks = [("Shenzhen TB, high score", te[te.y==1].sort_values("prob").iloc[-1]),
         ("Shenzhen normal, low score", te[te.y==0].sort_values("prob").iloc[0]),
         ("Montgomery TB, missed", mc[mc.y==1].sort_values("prob").iloc[0]),
         ("Montgomery normal, false alarm", mc[mc.y==0].sort_values("prob").iloc[-1])]
fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
for a, (title, r) in zip(ax, picks):
    im = Image.open(r.path).convert("L").resize((384, 384))
    x = norm(T.functional.to_dtype(T.functional.to_image(im), torch.float32, scale=True).repeat(3,1,1))[None]
    out = m(x); A = acts["a"]; g = torch.autograd.grad(out.sum(), A)[0]
    cam = F.relu((g.mean((2,3), keepdim=True) * A).sum(1))[0]
    cam = F.interpolate(cam[None,None], size=(384,384), mode="bilinear")[0,0].detach().numpy()
    a.imshow(im, cmap="gray"); a.imshow(cam/ (cam.max()+1e-8), cmap="jet", alpha=0.35)
    a.set_title(f"{title}\nscore={r.prob:.2f}", fontsize=10); a.axis("off")
plt.tight_layout(); plt.savefig("figures/gradcam_panel.png", dpi=90)
print("saved")
