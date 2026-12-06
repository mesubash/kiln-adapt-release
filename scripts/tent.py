"""Competitor C1: Tent for YOLO11-OBB (rules.md). Usage: python scripts/tent.py <data_dir> <work_dir>  (env KILN_SEED, KILN_DEVICE)"""
import glob, os, sys
import cv2, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P  # noqa: E402
from ultralytics import YOLO  # noqa: E402
seed = int(os.environ.get("KILN_SEED", "0")); torch.manual_seed(seed); rng = np.random.default_rng(seed)
dev = torch.device("mps" if P.DEV == "mps" else ("cuda" if P.DEV not in ("cpu", "mps") else "cpu"))
y = YOLO(f"{P.WORK}/runs/source/weights/best.pt")
net = y.model.to(dev).float()
for p in net.parameters():
    p.requires_grad_(False)
bn = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
params = []
for m in bn:
    m.weight.requires_grad_(True); m.bias.requires_grad_(True); params += [m.weight, m.bias]
opt = torch.optim.SGD(params, lr=1e-4, momentum=0.9)
net.eval()
for m in bn:
    m.train()
nc = net.model[-1].nc
imgs = sorted(glob.glob(f"{P.DATA}/dk_A/images/*.png")); rng.shuffle(imgs)
for k in range(0, len(imgs), 64):
    x = np.stack([cv2.imread(f)[:, :, ::-1] for f in imgs[k:k + 64]]).astype(np.float32) / 255.0
    x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(dev)
    out = net(x)
    out = out[0] if isinstance(out, (list, tuple)) else out          # (B, 4 + nc + 1, N), class scores already sigmoid
    p = out[:, 4:4 + nc, :].clamp(1e-6, 1 - 1e-6)
    top = p.max(1).values.topk(min(100, p.shape[-1]), dim=1).indices  # 100 highest-scoring anchors per tile
    pt = torch.gather(p, 2, top.unsqueeze(1).expand(-1, nc, -1))
    loss = -(pt * pt.log() + (1 - pt) * (1 - pt).log()).sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
net.eval()
y.model = net
r = P.evaluate("tent_dkT", y, f"{P.DATA}/dk_T", {})
P.say("tent CA mAP50 on T", round(P.ap(r["all"][1], r["all"][3], r["all"][4]), 2))
