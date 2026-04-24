import os
import io
import torch
import torch.nn as nn
import torchvision.transforms as tfs
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import sys

# Add net folder to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'net'))
from models import FFA
from metrics import psnr, ssim
from typing import Optional

app = FastAPI(title="FFA-Net Image Dehazing API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
net = None

@app.on_event("startup")
def load_model():
    global net
    model_path = os.path.join(os.path.dirname(__file__), "net", "trained_models", "ots_train_ffa_3_19.pk")

    print(f"Loading model on {device}...")

    ckp = torch.load(model_path, map_location=device, weights_only=False)

    net = FFA(gps=3, blocks=19)
    net = nn.DataParallel(net)
    net.load_state_dict(ckp['model'])
    net = net.to(device)
    net.eval()

    print("✅ Model loaded successfully")


@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("index.html", "r") as f:
        return f.read()


@app.post("/predict")
async def predict(file: UploadFile = File(...), gt_file: Optional[UploadFile] = File(None)):
    if net is None:
        return {"error": "Model not loaded"}

    try:
        contents = await file.read()
        haze = Image.open(io.BytesIO(contents)).convert('RGB')

        # Resize (important for CPU)
        max_size = 800
        if max(haze.size) > max_size:
            haze.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

        # 🛠️ FIXED: Use the exact normalization from data_utils.py
        transform = tfs.Compose([
            tfs.ToTensor(),
            tfs.Normalize(mean=[0.64, 0.6, 0.58], std=[0.14, 0.15, 0.152])
        ])

        haze1 = transform(haze).unsqueeze(0).to(device)

        # Inference
        with torch.no_grad():
            pred = net(haze1)

        # 🛠️ FIXED: Model predicts in [0, 1] natively. Do not add 0.5!
        ts = pred.squeeze().cpu()
        ts = ts.clamp(0,1)

        # Convert to image
        pil_img = tfs.ToPILImage()(ts)

        # Return image
        img_byte_arr = io.BytesIO()
        pil_img.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)
        
        headers = {}
        if gt_file is not None and getattr(gt_file, 'filename', '') != '':
            gt_contents = await gt_file.read()
            gt_img = Image.open(io.BytesIO(gt_contents)).convert('RGB')
            gt_img = gt_img.resize(haze.size, Image.Resampling.LANCZOS)
            gt_tensor = tfs.ToTensor()(gt_img).unsqueeze(0).to('cpu')
            
            haze_tensor = tfs.ToTensor()(haze).unsqueeze(0).to('cpu')
            pred_clamped = ts.unsqueeze(0).to('cpu') # pred was [1, 3, H, W] but ts is [3, H, W]
            
            psnr_before = psnr(haze_tensor, gt_tensor)
            ssim_before = ssim(haze_tensor, gt_tensor).item()
            
            psnr_after = psnr(pred_clamped, gt_tensor)
            ssim_after = ssim(pred_clamped, gt_tensor).item()
            
            headers["X-PSNR-Before"] = f"{psnr_before:.2f}"
            headers["X-SSIM-Before"] = f"{ssim_before:.4f}"
            headers["X-PSNR-After"] = f"{psnr_after:.2f}"
            headers["X-SSIM-After"] = f"{ssim_after:.4f}"
            headers["Access-Control-Expose-Headers"] = "X-PSNR-Before, X-SSIM-Before, X-PSNR-After, X-SSIM-After"

        return StreamingResponse(img_byte_arr, media_type="image/png", headers=headers)

    except Exception as e:
        print("ERROR:", e)
        return {"error": str(e)}