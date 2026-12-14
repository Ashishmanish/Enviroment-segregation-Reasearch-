import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
import uvicorn

# ==============================================================================
# 1. MODEL ARCHITECTURE & SWM 2026 GUIDANCE (SELF-CONTAINED)
# ==============================================================================
CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

SWM_2026_GUIDANCE = {
    "metal": {
        "stream": "Dry Recyclable Waste (Blue Bin)",
        "en": "Rinse food residue, crush cans to save volume, and place in the Dry Recyclable (Blue) bin or sell via an authorized kabadiwala / MRF.",
        "hi": "खाद्य अवशेष धो लें, जगह बचाने के लिए डिब्बों को दबा दें, और सूखे पुनर्चक्रण (नीले) डिब्बे में डालें या अधिकृत कबाड़ीवाले को दें।"
    },
    "plastic": {
        "stream": "Dry Recyclable Waste (Blue Bin)",
        "en": "Empty liquids, remove caps/labels if possible, and place in the Dry Recyclable (Blue) bin.",
        "hi": "तरल पदार्थ खाली करें और सूखे पुनर्चक्रण (नीले) डिब्बे में डालें।"
    },
    "paper": {
        "stream": "Dry Recyclable Waste (Blue Bin)",
        "en": "Keep dry and unsoiled; flatten and place in the Dry Recyclable (Blue) bin.",
        "hi": "सूखा और साफ रखें; मोड़कर नीले डिब्बे में डालें।"
    },
    "cardboard": {
        "stream": "Dry Recyclable Waste (Blue Bin)",
        "en": "Flatten boxes and remove plastic tape before placing in the Dry Recyclable (Blue) bin.",
        "hi": "डिब्बों को चपटा करें और नीले डिब्बे में डालने से पहले प्लास्टिक टेप हटा दें।"
    },
    "glass": {
        "stream": "Dry Recyclable Waste (Blue Bin)",
        "en": "Rinse carefully without breaking and place in the Dry Recyclable (Blue) bin.",
        "hi": "बिना तोड़े सावधानी से धोएं और नीले डिब्बे में रखें।"
    },
    "trash": {
        "stream": "Residual / Special Care Waste (Black/Red Bin)",
        "en": "Non-recyclable residual waste. Wrap securely and dispose of in the designated residual/sanitary stream per SWM Rules, 2026.",
        "hi": "गैर-पुनर्चक्रण योग्य कचरा। इसे सुरक्षित रूप से लपेटें और निर्धारित डिब्बे में डालें।"
    }
}

class CBAM(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.SiLU(),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_p = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_p = F.adaptive_max_pool2d(x, 1).view(b, c)
        ch_att = torch.sigmoid(self.mlp(avg_p) + self.mlp(max_p)).view(b, c, 1, 1)
        x = x * ch_att
        sp_att = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], dim=1)))
        return x * sp_att

class TARNetV3(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        self.rgb_stream = base.features
        self.edge_stream = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48), nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(1280 + 64, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256), nn.SiLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=2, dilation=2, groups=256, bias=False),
            nn.BatchNorm2d(256), nn.SiLU(),
            nn.Conv2d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256), nn.SiLU()
        )
        self.cbam = CBAM(256, reduction=8)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, rgb, edge):
        f_rgb = self.rgb_stream(rgb)
        f_edge = self.edge_stream(edge)
        if f_edge.shape[-2:] != f_rgb.shape[-2:]:
            f_edge = F.adaptive_avg_pool2d(f_edge, f_rgb.shape[-2:])
        fused = self.cbam(self.fusion_conv(torch.cat([f_rgb, f_edge], dim=1)))
        return self.classifier(fused)

class EcoSmartClassifier:
    def __init__(self, weights_path="ecosmart_results_v3/best_tarnet_v3.pth"):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights not found at: {os.path.abspath(weights_path)}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TARNetV3(num_classes=len(CLASSES)).to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=torch.device("cpu")))
        self.model.eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def predict_from_bytes(self, file_bytes, use_tta=True):
        arr = np.frombuffer(file_bytes, np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Could not decode uploaded image")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (256, 256), interpolation=cv2.INTER_AREA)

        rgb = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        rgb = (rgb - self.mean) / self.std

        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.sqrt(sobelx**2 + sobely**2)
        edge_mag = (edge_mag - edge_mag.mean()) / (edge_mag.std() + 1e-6)
        edge = torch.from_numpy(edge_mag).unsqueeze(0).unsqueeze(0).float().to(self.device)

        with torch.no_grad():
            logits = self.model(rgb, edge)
            if use_tta:
                l2 = self.model(torch.flip(rgb, [3]), torch.flip(edge, [3]))
                l3 = self.model(torch.flip(rgb, [2]), torch.flip(edge, [2]))
                l4 = self.model(torch.rot90(rgb, 1, [2, 3]), torch.rot90(edge, 1, [2, 3]))
                logits = (logits + l2 + l3 + l4) / 4.0
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        ranked_idx = np.argsort(probs)[::-1]
        top3 = [{"label": CLASSES[i], "confidence": round(float(probs[i]) * 100, 2)} for i in ranked_idx[:3]]
        top = top3[0]
        info = SWM_2026_GUIDANCE[top["label"]]

        return {
            "primary_label": top["label"],
            "confidence": top["confidence"],
            "requires_user_confirmation": top["confidence"] < 75.0,
            "alternatives": top3[1:],
            "swm_stream": info["stream"],
            "guidance_en": info["en"],
            "guidance_hi": info["hi"],
            "eco_points_awarded": 10 if top["label"] != "trash" else 5
        }

app = FastAPI(title="EcoSmart AI Waste Classifier")
classifier = EcoSmartClassifier("ecosmart_results_v3/best_tarnet_v3.pth")

@app.get("/", response_class=HTMLResponse)
def home():
    return r"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
        <title>EcoSmart • Kibo-Inspired Waste Classifier</title>
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Quicksand:wght@600;700&display=swap" rel="stylesheet">
        <style>
            :root {
                --olive: #90A73D;
                --olive-dark: #74942C;
                --leaf: #4EA311;
                --lime: #A3D635;
                --cream: #FFFCDD;
                --canvas: #EAF1BD;
                --forest: #2F3918;
                --deep-olive: #284412;
                --sage: #C6D7CB;
                --taupe: #91867C;
                --sun: #F9DF24;
                --coral: #E54B3C;
                --blue-bin: #2563EB;
                --blue-bin-bg: #DBEAFE;
                --radius-card: 18px;
                --radius-tile: 14px;
                --radius-pill: 9999px;
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
                -webkit-tap-highlight-color: transparent;
            }

            body {
                font-family: 'Manrope', -apple-system, BlinkMacSystemFont, sans-serif;
                background: var(--canvas);
                color: var(--forest);
                min-height: 100vh;
                display: flex;
                justify-content: center;
                align-items: flex-start;
                padding: 0;
            }

            @media (min-width: 560px) {
                body {
                    padding: 24px 16px;
                }
            }

            .app-shell {
                width: 100%;
                max-width: 440px;
                min-height: 100vh;
                background: var(--cream);
                display: flex;
                flex-direction: column;
                position: relative;
                overflow-x: hidden;
            }

            @media (min-width: 560px) {
                .app-shell {
                    min-height: 820px;
                    max-height: 92vh;
                    border-radius: 30px;
                    border: 2.5px solid var(--forest);
                    overflow: hidden;
                }
            }

            /* Top Kibo Bar */
            .topbar {
                background: var(--olive);
                color: var(--cream);
                padding: 14px 18px;
                display: flex;
                align-items: center;
                justify-content: space-between;
                border-bottom: 2px solid var(--forest);
                flex-shrink: 0;
            }

            .brand {
                display: flex;
                align-items: center;
                gap: 10px;
            }

            .brand-badge {
                width: 34px;
                height: 34px;
                border-radius: 50%;
                background: var(--cream);
                border: 1.5px solid var(--forest);
                display: grid;
                place-items: center;
            }

            .brand-text {
                display: flex;
                flex-direction: column;
                line-height: 1.05;
            }

            .brand-title {
                font-family: 'Quicksand', sans-serif;
                font-weight: 700;
                font-size: 19px;
                letter-spacing: 0.4px;
                color: var(--cream);
            }

            .brand-sub {
                font-size: 10.5px;
                font-weight: 600;
                color: #F4F9D2;
                letter-spacing: 0.3px;
            }

            .topbar-actions {
                display: flex;
                align-items: center;
                gap: 8px;
            }

            .points-pill {
                background: var(--deep-olive);
                color: var(--sun);
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-pill);
                padding: 5px 11px;
                font-size: 12px;
                font-weight: 800;
                display: flex;
                align-items: center;
                gap: 4px;
                cursor: pointer;
            }

            .lang-toggle {
                background: var(--cream);
                color: var(--forest);
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-pill);
                padding: 5px 10px;
                font-size: 11px;
                font-weight: 800;
                cursor: pointer;
                font-family: 'Manrope', sans-serif;
            }

            /* Scrollable Main Area */
            .content {
                flex: 1;
                overflow-y: auto;
                padding: 18px 18px 92px;
                scroll-behavior: smooth;
            }

            .screen {
                display: none;
                animation: fadeSlide 0.25s ease-out;
            }

            .screen.active {
                display: block;
            }

            @keyframes fadeSlide {
                from { opacity: 0; transform: translateY(6px); }
                to { opacity: 1; transform: translateY(0); }
            }

            h1, h2, h3 {
                font-family: 'Quicksand', sans-serif;
                font-weight: 700;
                color: var(--forest);
            }

            /* Mascot Greeting Hero */
            .hero-card {
                background: #FFFFFF;
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-card);
                padding: 14px 16px;
                display: flex;
                align-items: center;
                gap: 14px;
                margin-bottom: 16px;
            }

            .mascot-wrap {
                width: 64px;
                height: 64px;
                flex-shrink: 0;
                display: grid;
                place-items: center;
                background: var(--canvas);
                border: 1.5px solid var(--forest);
                border-radius: 16px;
                position: relative;
            }

            .mascot-svg {
                width: 52px;
                height: 52px;
                animation: sproutBob 3.2s ease-in-out infinite;
            }

            @keyframes sproutBob {
                0%, 100% { transform: translateY(0); }
                50% { transform: translateY(-3px); }
            }

            .hero-copy h2 {
                font-size: 17px;
                margin-bottom: 3px;
            }

            .hero-copy p {
                font-size: 12.5px;
                color: var(--taupe);
                line-height: 1.4;
                font-weight: 500;
            }

            /* Upload / Scanner Zone */
            .upload-card {
                background: #FFFFFF;
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-card);
                padding: 16px;
                margin-bottom: 16px;
            }

            .dropzone {
                background: var(--cream);
                border: 2px dashed var(--olive);
                border-radius: var(--radius-tile);
                padding: 22px 14px;
                text-align: center;
                cursor: pointer;
                transition: background 0.2s, border-color 0.2s, transform 0.15s;
                position: relative;
            }

            .dropzone.dragover {
                background: var(--canvas);
                border-color: var(--forest);
                transform: scale(0.99);
            }

            .dropzone-icon {
                width: 48px;
                height: 48px;
                border-radius: 50%;
                background: var(--sage);
                border: 1.5px solid var(--forest);
                display: grid;
                place-items: center;
                margin: 0 auto 10px;
                color: var(--forest);
            }

            .dropzone-title {
                font-family: 'Quicksand', sans-serif;
                font-weight: 700;
                font-size: 15.5px;
                margin-bottom: 4px;
            }

            .dropzone-sub {
                font-size: 12px;
                color: var(--taupe);
                font-weight: 500;
            }

            .preview-box {
                display: none;
                margin-top: 12px;
                position: relative;
                border-radius: var(--radius-tile);
                overflow: hidden;
                border: 1.5px solid var(--forest);
                background: #F4F6E8;
            }

            .preview-box img {
                width: 100%;
                max-height: 230px;
                object-fit: cover;
                display: block;
            }

            .preview-clear {
                position: absolute;
                top: 8px;
                right: 8px;
                background: var(--cream);
                color: var(--forest);
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-pill);
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 700;
                cursor: pointer;
            }

            .action-row {
                display: flex;
                gap: 10px;
                margin-top: 14px;
            }

            .btn-pill {
                flex: 1;
                border-radius: var(--radius-pill);
                padding: 12px 18px;
                font-family: 'Quicksand', sans-serif;
                font-weight: 700;
                font-size: 15px;
                cursor: pointer;
                border: 1.5px solid var(--forest);
                display: inline-flex;
                align-items: center;
                justify-content: center;
                gap: 8px;
                transition: transform 0.12s, background 0.2s;
            }

            .btn-pill:active {
                transform: scale(0.97);
            }

            .btn-primary {
                background: var(--olive);
                color: var(--cream);
            }

            .btn-primary:hover {
                background: var(--olive-dark);
            }

            .btn-primary:disabled {
                opacity: 0.65;
                cursor: not-allowed;
            }

            .btn-secondary {
                background: var(--sage);
                color: var(--forest);
                flex: 0 0 auto;
                padding: 12px 15px;
                font-size: 13px;
            }

            .btn-outline {
                background: transparent;
                color: var(--forest);
            }

            /* Loading Banner */
            .loading-card {
                display: none;
                background: var(--canvas);
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-card);
                padding: 18px;
                text-align: center;
                margin-bottom: 16px;
            }

            .spinner-sprout {
                width: 36px;
                height: 36px;
                border: 3px solid var(--sage);
                border-top-color: var(--forest);
                border-radius: 50%;
                margin: 0 auto 10px;
                animation: spin 0.8s linear infinite;
            }

            @keyframes spin {
                to { transform: rotate(360deg); }
            }

            /* Classification Result Screen (Kibo "Nice One!" + Material Detail) */
            .result-wrapper {
                display: none;
                position: relative;
            }

            .result-wrapper.visible {
                display: block;
                animation: fadeSlide 0.3s ease-out;
            }

            .confetti-layer {
                position: relative;
                overflow: hidden;
            }

            .result-banner {
                background: var(--olive);
                color: var(--cream);
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-card);
                padding: 16px;
                margin-bottom: 14px;
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 12px;
            }

            .result-banner-left {
                flex: 1;
            }

            .status-chip {
                display: inline-flex;
                align-items: center;
                gap: 5px;
                background: var(--deep-olive);
                color: var(--sun);
                border-radius: var(--radius-pill);
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 800;
                margin-bottom: 6px;
                text-transform: uppercase;
                letter-spacing: 0.4px;
            }

            .result-category {
                font-family: 'Quicksand', sans-serif;
                font-size: 26px;
                font-weight: 700;
                color: var(--cream);
                line-height: 1.1;
                text-transform: capitalize;
            }

            .result-eco-tag {
                margin-top: 6px;
                display: inline-block;
                background: var(--cream);
                color: var(--forest);
                border: 1px solid var(--forest);
                border-radius: var(--radius-pill);
                padding: 3px 10px;
                font-size: 11.5px;
                font-weight: 800;
            }

            /* Circular Confidence Ring (from Kibo Progress Screen) */
            .ring-box {
                width: 82px;
                height: 82px;
                position: relative;
                flex-shrink: 0;
                background: var(--cream);
                border-radius: 50%;
                border: 1.5px solid var(--forest);
                display: grid;
                place-items: center;
            }

            .ring-svg {
                width: 72px;
                height: 72px;
                transform: rotate(-90deg);
            }

            .ring-bg {
                fill: none;
                stroke: var(--sage);
                stroke-width: 7;
            }

            .ring-fill {
                fill: none;
                stroke: var(--leaf);
                stroke-width: 7;
                stroke-linecap: round;
                transition: stroke-dashoffset 0.7s ease;
            }

            .ring-label {
                position: absolute;
                text-align: center;
                line-height: 1;
            }

            .ring-pct {
                font-family: 'Quicksand', sans-serif;
                font-size: 15px;
                font-weight: 700;
                color: var(--forest);
            }

            .ring-sub {
                font-size: 9px;
                font-weight: 700;
                color: var(--taupe);
                display: block;
                margin-top: 2px;
            }

            /* Confirmation Warning Banner (<75%) */
            .confirm-alert {
                display: none;
                background: #FFF1EF;
                border: 1.5px solid var(--coral);
                border-radius: var(--radius-tile);
                padding: 11px 13px;
                margin-bottom: 14px;
                font-size: 12.5px;
                color: #8A1F15;
                font-weight: 600;
                line-height: 1.4;
            }

            /* Smiling Bin Comparison Cards (from Kibo SORT IT!) */
            .bins-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 10px;
                margin-bottom: 14px;
            }

            .bin-card {
                background: #FFFFFF;
                border: 1.5px solid var(--sage);
                border-radius: var(--radius-tile);
                padding: 12px 10px;
                text-align: center;
                opacity: 0.52;
                transition: all 0.2s;
            }

            .bin-card.selected-blue {
                opacity: 1;
                background: var(--blue-bin-bg);
                border: 2px solid var(--forest);
            }

            .bin-card.selected-residual {
                opacity: 1;
                background: #FEE2E2;
                border: 2px solid var(--forest);
            }

            .bin-icon {
                font-size: 24px;
                margin-bottom: 4px;
            }

            .bin-name {
                font-family: 'Quicksand', sans-serif;
                font-weight: 700;
                font-size: 13.5px;
                color: var(--forest);
            }

            .bin-desc {
                font-size: 11px;
                color: var(--taupe);
                font-weight: 600;
                margin-top: 2px;
            }

            .bin-active-badge {
                display: none;
                margin-top: 6px;
                background: var(--forest);
                color: var(--cream);
                font-size: 10px;
                font-weight: 800;
                padding: 2px 8px;
                border-radius: var(--radius-pill);
            }

            .bin-card.selected-blue .bin-active-badge,
            .bin-card.selected-residual .bin-active-badge {
                display: inline-block;
            }

            /* Guidance Explanation Card ("Why does it go here?") */
            .detail-card {
                background: #FFFFFF;
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-card);
                padding: 15px;
                margin-bottom: 14px;
            }

            .detail-header {
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 8px;
            }

            .detail-header h3 {
                font-size: 15px;
            }

            .stream-pill {
                background: var(--sage);
                color: var(--forest);
                border: 1px solid var(--forest);
                border-radius: var(--radius-pill);
                padding: 3px 9px;
                font-size: 10.5px;
                font-weight: 800;
            }

            .guidance-block {
                background: var(--cream);
                border-radius: 12px;
                padding: 11px 12px;
                font-size: 13px;
                line-height: 1.5;
                color: var(--forest);
                margin-bottom: 10px;
                border: 1px solid #E2DFBA;
            }

            .guidance-block strong {
                font-size: 11px;
                text-transform: uppercase;
                letter-spacing: 0.4px;
                color: var(--olive-dark);
                display: block;
                margin-bottom: 3px;
            }

            .alts-row {
                display: flex;
                flex-wrap: wrap;
                gap: 6px;
                align-items: center;
                margin-top: 6px;
            }

            .alts-label {
                font-size: 11.5px;
                font-weight: 700;
                color: var(--taupe);
                margin-right: 2px;
            }

            .alt-chip {
                background: var(--sage);
                color: var(--forest);
                border: 1px solid var(--forest);
                border-radius: var(--radius-pill);
                padding: 3px 9px;
                font-size: 11px;
                font-weight: 700;
                text-transform: capitalize;
            }

            /* Guide Screen (Kibo Material Tabs & "What Can Go Here?") */
            .section-title {
                font-size: 18px;
                margin-bottom: 4px;
            }

            .section-sub {
                font-size: 12.5px;
                color: var(--taupe);
                margin-bottom: 14px;
                font-weight: 500;
            }

            .tabs-scroll {
                display: flex;
                gap: 8px;
                overflow-x: auto;
                padding-bottom: 8px;
                margin-bottom: 12px;
                scrollbar-width: none;
            }

            .tabs-scroll::-webkit-scrollbar { display: none; }

            .cat-tab {
                background: #FFFFFF;
                color: var(--forest);
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-pill);
                padding: 7px 14px;
                font-size: 12.5px;
                font-weight: 700;
                cursor: pointer;
                white-space: nowrap;
                text-transform: capitalize;
            }

            .cat-tab.active {
                background: var(--olive);
                color: var(--cream);
            }

            .impact-callout {
                background: var(--olive);
                color: var(--cream);
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-card);
                padding: 14px 16px;
                margin-bottom: 14px;
            }

            .impact-callout h3 {
                color: var(--cream);
                font-size: 15px;
                margin-bottom: 6px;
            }

            .impact-stats {
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 8px;
                margin-top: 10px;
            }

            .impact-stat {
                background: rgba(255, 252, 221, 0.16);
                border: 1px solid rgba(255, 252, 221, 0.45);
                border-radius: 12px;
                padding: 8px 6px;
                text-align: center;
            }

            .impact-stat strong {
                display: block;
                font-family: 'Quicksand', sans-serif;
                font-size: 15px;
                color: var(--sun);
            }

            .impact-stat span {
                font-size: 10.5px;
                color: var(--cream);
                font-weight: 600;
            }

            .tiles-grid {
                display: grid;
                grid-template-columns: repeat(2, 1fr);
                gap: 10px;
                margin-bottom: 14px;
            }

            .item-tile {
                background: var(--sage);
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-tile);
                padding: 12px;
                display: flex;
                align-items: center;
                gap: 9px;
                font-size: 12.5px;
                font-weight: 700;
            }

            .tile-emoji {
                width: 30px;
                height: 30px;
                border-radius: 8px;
                background: var(--cream);
                border: 1px solid var(--forest);
                display: grid;
                place-items: center;
                font-size: 16px;
                flex-shrink: 0;
            }

            /* Progress Screen (Kibo Progress Mockup) */
            .progress-featured {
                background: var(--olive);
                color: var(--cream);
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-card);
                padding: 16px;
                margin-bottom: 12px;
            }

            .progress-featured-label {
                font-size: 12px;
                font-weight: 700;
                opacity: 0.92;
            }

            .progress-featured-val {
                font-family: 'Quicksand', sans-serif;
                font-size: 30px;
                font-weight: 700;
                margin: 2px 0 8px;
            }

            .rank-badge {
                display: inline-block;
                background: var(--deep-olive);
                color: var(--sun);
                border-radius: var(--radius-pill);
                padding: 4px 12px;
                font-size: 11.5px;
                font-weight: 700;
            }

            .metrics-two {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 12px;
                margin-bottom: 14px;
            }

            .metric-card {
                background: #FFFFFF;
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-card);
                padding: 14px 12px;
                text-align: center;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
            }

            .metric-title {
                font-size: 12px;
                font-weight: 700;
                color: var(--taupe);
                margin-bottom: 8px;
            }

            .streak-val {
                font-family: 'Quicksand', sans-serif;
                font-size: 26px;
                font-weight: 700;
                color: var(--olive-dark);
            }

            .history-list {
                display: flex;
                flex-direction: column;
                gap: 8px;
            }

            .history-item {
                background: #FFFFFF;
                border: 1.5px solid var(--forest);
                border-radius: var(--radius-tile);
                padding: 10px 12px;
                display: flex;
                align-items: center;
                justify-content: space-between;
                font-size: 12.5px;
            }

            .history-left strong {
                text-transform: capitalize;
                font-family: 'Quicksand', sans-serif;
                font-size: 14px;
            }

            .history-left span {
                display: block;
                font-size: 11px;
                color: var(--taupe);
            }

            .history-pts {
                background: var(--canvas);
                border: 1px solid var(--forest);
                border-radius: var(--radius-pill);
                padding: 3px 9px;
                font-weight: 800;
                font-size: 11.5px;
                color: var(--deep-olive);
            }

            /* Persistent Bottom Navigation Bar (Kibo #90A73D bar) */
            .bottom-nav {
                position: absolute;
                bottom: 0;
                left: 0;
                right: 0;
                height: 66px;
                background: var(--olive);
                border-top: 2px solid var(--forest);
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                padding: 4px 10px;
                z-index: 20;
            }

            @media (max-width: 559px) {
                .bottom-nav {
                    position: fixed;
                    max-width: 440px;
                    margin: 0 auto;
                }
            }

            .nav-btn {
                background: transparent;
                border: none;
                color: rgba(255, 252, 221, 0.78);
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                gap: 3px;
                font-family: 'Manrope', sans-serif;
                font-size: 11px;
                font-weight: 700;
                cursor: pointer;
                border-radius: 14px;
                transition: background 0.15s, color 0.15s;
            }

            .nav-btn.active {
                color: var(--cream);
                background: rgba(47, 57, 24, 0.22);
            }

            .nav-btn svg {
                width: 22px;
                height: 22px;
                stroke: currentColor;
                fill: none;
                stroke-width: 2;
                stroke-linecap: round;
                stroke-linejoin: round;
            }
        </style>
    </head>
    <body>
        <div class="app-shell">
            <!-- Kibo-inspired Top App Bar -->
            <header class="topbar">
                <div class="brand">
                    <div class="brand-badge" aria-hidden="true">
                        <svg width="22" height="22" viewBox="0 0 36 36">
                            <ellipse cx="18" cy="30" rx="11" ry="4" fill="#91867C"/>
                            <path d="M18 29 C18 20, 18 15, 18 13" stroke="#2F3918" stroke-width="2.5" stroke-linecap="round"/>
                            <path d="M18 16 C12 16, 7 12, 8 7 C13 7, 17 10, 18 16Z" fill="#4EA311" stroke="#2F3918" stroke-width="1.6"/>
                            <path d="M18 14 C24 14, 29 10, 28 5 C23 5, 19 8, 18 14Z" fill="#90A73D" stroke="#2F3918" stroke-width="1.6"/>
                        </svg>
                    </div>
                    <div class="brand-text">
                        <span class="brand-title">ECOSMART</span>
                        <span class="brand-sub">TAR-Net v3 • SWM 2026</span>
                    </div>
                </div>
                <div class="topbar-actions">
                    <button class="lang-toggle" id="langBtn" onclick="toggleLang()" title="Switch guidance language">EN / HI</button>
                    <button class="points-pill" onclick="switchTab('progress')" title="View Eco-Points">
                        <span>★</span><span id="topPoints">0</span><span>pts</span>
                    </button>
                </div>
            </header>

            <!-- Scrollable View Area -->
            <main class="content">
                <!-- TAB 1: SCAN / CLASSIFIER -->
                <section id="screen-scan" class="screen active">
                    <div class="hero-card">
                        <div class="mascot-wrap">
                            <svg class="mascot-svg" viewBox="0 0 64 64" aria-hidden="true">
                                <ellipse cx="32" cy="54" rx="20" ry="6" fill="#91867C" stroke="#2F3918" stroke-width="2"/>
                                <path d="M32 52 V28" stroke="#2F3918" stroke-width="3.5" stroke-linecap="round"/>
                                <path d="M32 32 C20 32, 11 24, 13 13 C23 13, 30 20, 32 32Z" fill="#4EA311" stroke="#2F3918" stroke-width="2"/>
                                <path d="M32 28 C44 28, 53 20, 51 9 C41 9, 34 16, 32 28Z" fill="#A3D635" stroke="#2F3918" stroke-width="2"/>
                                <circle cx="28" cy="40" r="2.2" fill="#2F3918"/>
                                <circle cx="36" cy="40" r="2.2" fill="#2F3918"/>
                                <path d="M29 44 Q32 47 35 44" fill="none" stroke="#2F3918" stroke-width="2" stroke-linecap="round"/>
                            </svg>
                        </div>
                        <div class="hero-copy">
                            <h2>Hi! I'm EcoSmart</h2>
                            <p>Your green buddy in action. Snap or upload waste to sort it per SWM Rules 2026.</p>
                        </div>
                    </div>

                    <div class="upload-card">
                        <input type="file" id="fileInput" accept="image/*" style="display:none" onchange="handleFileSelect(event)" />
                        <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
                            <div class="dropzone-icon">
                                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                                    <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                                    <circle cx="12" cy="13" r="4"/>
                                </svg>
                            </div>
                            <div class="dropzone-title">Tap to upload or drop an item</div>
                            <div class="dropzone-sub">Cardboard, Glass, Metal, Paper, Plastic, or Trash</div>
                        </div>

                        <div class="preview-box" id="previewBox">
                            <img id="previewImg" alt="Selected waste item preview" />
                            <button class="preview-clear" type="button" onclick="clearSelection()">Change</button>
                        </div>

                        <div class="action-row">
                            <button class="btn-pill btn-primary" id="classifyBtn" type="button" onclick="classifyWaste()">
                                <span>Classify Waste</span>
                            </button>
                            <button class="btn-pill btn-secondary" type="button" onclick="switchTab('guide')">
                                Guide
                            </button>
                        </div>
                    </div>

                    <div class="loading-card" id="loadingCard">
                        <div class="spinner-sprout"></div>
                        <h3 style="font-size:15px;">Inspecting material &amp; edges...</h3>
                        <p style="font-size:12px; color:var(--taupe); margin-top:3px;">Running TAR-Net v3 with 4x TTA</p>
                    </div>

                    <!-- Result Card (Kibo "Nice One!" + Guidance) -->
                    <div class="result-wrapper" id="resultWrapper">
                        <div class="result-banner">
                            <div class="result-banner-left">
                                <div class="status-chip" id="resultStatusChip">Nice One! Sorted</div>
                                <div class="result-category" id="resCategory">-</div>
                                <span class="result-eco-tag" id="resPoints">+10 Eco-Points</span>
                            </div>
                            <div class="ring-box">
                                <svg class="ring-svg" viewBox="0 0 80 80">
                                    <circle class="ring-bg" cx="40" cy="40" r="32"></circle>
                                    <circle class="ring-fill" id="confRing" cx="40" cy="40" r="32" stroke-dasharray="201.06" stroke-dashoffset="201.06"></circle>
                                </svg>
                                <div class="ring-label">
                                    <span class="ring-pct" id="resConf">0%</span>
                                    <span class="ring-sub">Match</span>
                                </div>
                            </div>
                        </div>

                        <div class="confirm-alert" id="confirmAlert">
                            Confidence is below 75%. Please double-check the top alternatives below before disposing.
                        </div>

                        <div class="bins-grid">
                            <div class="bin-card" id="binBlue">
                                <div class="bin-icon">♻️</div>
                                <div class="bin-name">Blue Bin</div>
                                <div class="bin-desc">Dry Recyclable</div>
                                <span class="bin-active-badge">PUT IT HERE</span>
                            </div>
                            <div class="bin-card" id="binResidual">
                                <div class="bin-icon">🗑️</div>
                                <div class="bin-name">Black / Red Bin</div>
                                <div class="bin-desc">Residual / Special</div>
                                <span class="bin-active-badge">PUT IT HERE</span>
                            </div>
                        </div>

                        <div class="detail-card">
                            <div class="detail-header">
                                <h3>Why does it go here?</h3>
                                <span class="stream-pill" id="resStream">-</span>
                            </div>
                            <div class="guidance-block" id="guidanceEnBox">
                                <strong>English • SWM Rules 2026</strong>
                                <span id="resEn">-</span>
                            </div>
                            <div class="guidance-block" id="guidanceHiBox">
                                <strong>हिन्दी • SWM नियम 2026</strong>
                                <span id="resHi">-</span>
                            </div>
                            <div class="alts-row">
                                <span class="alts-label">Alternatives:</span>
                                <div id="resAlts" style="display:flex; gap:6px; flex-wrap:wrap;"></div>
                            </div>
                        </div>

                        <button class="btn-pill btn-outline" style="width:100%; background:#FFFFFF;" type="button" onclick="clearSelection()">
                            Scan Another Item
                        </button>
                    </div>
                </section>

                <!-- TAB 2: GUIDE ("What Can Go Here?") -->
                <section id="screen-guide" class="screen">
                    <h2 class="section-title">What Can Go Here?</h2>
                    <p class="section-sub">Explore SWM 2026 segregation rules by material stream.</p>

                    <div class="tabs-scroll" id="guideTabs"></div>

                    <div class="impact-callout" id="guideCallout"></div>

                    <h3 style="font-size:15px; margin-bottom:10px;">Common Items in This Category</h3>
                    <div class="tiles-grid" id="guideTiles"></div>

                    <div class="detail-card" id="guideRuleCard"></div>
                </section>

                <!-- TAB 3: PROGRESS (Eco-Flow & History) -->
                <section id="screen-progress" class="screen">
                    <div class="hero-card">
                        <div class="mascot-wrap">
                            <svg class="mascot-svg" viewBox="0 0 64 64" aria-hidden="true">
                                <ellipse cx="32" cy="54" rx="20" ry="6" fill="#91867C" stroke="#2F3918" stroke-width="2"/>
                                <path d="M32 52 V28" stroke="#2F3918" stroke-width="3.5" stroke-linecap="round"/>
                                <path d="M32 32 C20 32, 11 24, 13 13 C23 13, 30 20, 32 32Z" fill="#4EA311" stroke="#2F3918" stroke-width="2"/>
                                <path d="M32 28 C44 28, 53 20, 51 9 C41 9, 34 16, 32 28Z" fill="#A3D635" stroke="#2F3918" stroke-width="2"/>
                                <circle cx="28" cy="40" r="2.2" fill="#2F3918"/>
                                <circle cx="36" cy="40" r="2.2" fill="#2F3918"/>
                                <path d="M28 44 Q32 48 36 44" fill="none" stroke="#2F3918" stroke-width="2" stroke-linecap="round"/>
                            </svg>
                        </div>
                        <div class="hero-copy">
                            <h2>Your Eco-Flow</h2>
                            <p>Every small action counts, keep your segregation streak growing!</p>
                        </div>
                    </div>

                    <div class="progress-featured">
                        <div class="progress-featured-label">Eco-Points Earned</div>
                        <div class="progress-featured-val"><span id="progPoints">0</span> pts</div>
                        <span class="rank-badge" id="progRank">Green Starter | Eco Explorer</span>
                    </div>

                    <div class="metrics-two">
                        <div class="metric-card">
                            <div class="metric-title">Recyclable Share</div>
                            <div class="ring-box" style="width:74px; height:74px;">
                                <svg class="ring-svg" style="width:66px; height:66px;" viewBox="0 0 80 80">
                                    <circle class="ring-bg" cx="40" cy="40" r="32"></circle>
                                    <circle class="ring-fill" id="recRing" cx="40" cy="40" r="32" stroke-dasharray="201.06" stroke-dashoffset="201.06"></circle>
                                </svg>
                                <div class="ring-label">
                                    <span class="ring-pct" id="progRecPct">0%</span>
                                </div>
                            </div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-title">Items Sorted</div>
                            <div class="streak-val" id="progCount">0</div>
                            <span style="font-size:11px; color:var(--taupe); font-weight:700;">This browser</span>
                        </div>
                    </div>

                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                        <h3 style="font-size:15px;">Recent Scans</h3>
                        <button type="button" onclick="resetProgress()" style="background:none; border:none; color:var(--taupe); font-size:11.5px; font-weight:700; cursor:pointer; text-decoration:underline;">Reset</button>
                    </div>
                    <div class="history-list" id="historyList"></div>
                </section>
            </main>

            <!-- Kibo Solid Olive Bottom Navigation -->
            <nav class="bottom-nav" aria-label="Main navigation">
                <button class="nav-btn active" id="nav-scan" onclick="switchTab('scan')">
                    <svg viewBox="0 0 24 24"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>
                    <span>Scan</span>
                </button>
                <button class="nav-btn" id="nav-guide" onclick="switchTab('guide')">
                    <svg viewBox="0 0 24 24"><path d="M7 19H4.815a1.83 1.83 0 0 1-1.57-.881 1.785 1.785 0 0 1-.004-1.784L7.196 9.5"/><path d="M11 19h8.2a1.8 1.8 0 0 0 1.55-.89 1.77 1.77 0 0 0 0-1.78L17.9 11.4"/><path d="M14 6.5l-1.9-3.3a1.8 1.8 0 0 0-3.1 0L6.6 7.4"/><path d="M9.5 16.5L7 19l2.5 2.5"/><path d="M15.5 11.5L18 9l-2.5-2.5"/></svg>
                    <span>Recycle</span>
                </button>
                <button class="nav-btn" id="nav-progress" onclick="switchTab('progress')">
                    <svg viewBox="0 0 24 24"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>
                    <span>Progress</span>
                </button>
            </nav>
        </div>

        <script>
            const GUIDE_DATA = {
                plastic: {
                    bin: "Dry Recyclable (Blue Bin)",
                    fact: "1 T-shirt = around 15 plastic bottles saved from landfill.",
                    stats: [["10 pts", "Eco-Points"], ["Blue Bin", "Stream"], ["100%", "Dry & Empty"]],
                    items: [["🧴", "Water Bottles"], ["🥡", "Food Tubs"], ["🧼", "Shampoo Jugs"], ["🥤", "Clean Cups"]],
                    en: "Empty liquids, remove caps/labels if possible, and place in the Dry Recyclable (Blue) bin.",
                    hi: "तरल पदार्थ खाली करें और सूखे पुनर्चक्रण (नीले) डिब्बे में डालें।"
                },
                paper: {
                    bin: "Dry Recyclable (Blue Bin)",
                    fact: "Recycling 1 ton of clean paper saves ~17 mature trees.",
                    stats: [["10 pts", "Eco-Points"], ["Blue Bin", "Stream"], ["Keep Dry", "Rule"]],
                    items: [["📰", "Newspapers"], ["📓", "Notebooks"], ["✉️", "Envelopes"], ["🛍️", "Paper Bags"]],
                    en: "Keep dry and unsoiled; flatten and place in the Dry Recyclable (Blue) bin.",
                    hi: "सूखा और साफ रखें; मोड़कर नीले डिब्बे में डालें।"
                },
                cardboard: {
                    bin: "Dry Recyclable (Blue Bin)",
                    fact: "Flattening boxes saves up to 70% bin & collection truck space.",
                    stats: [["10 pts", "Eco-Points"], ["Blue Bin", "Stream"], ["No Tape", "Prep"]],
                    items: [["📦", "Shipping Boxes"], ["🥣", "Cereal Cartons"], ["🧻", "Paper Rolls"], ["🗂️", "Kraft Sleeves"]],
                    en: "Flatten boxes and remove plastic tape before placing in the Dry Recyclable (Blue) bin.",
                    hi: "डिब्बों को चपटा करें और नीले डिब्बे में डालने से पहले प्लास्टिक टेप हटा दें।"
                },
                metal: {
                    bin: "Dry Recyclable (Blue Bin)",
                    fact: "Recycling an aluminum can saves 95% of the energy to make a new one.",
                    stats: [["10 pts", "Eco-Points"], ["Blue Bin", "Stream"], ["Rinse", "Prep"]],
                    items: [["🥫", "Food Tins"], ["🥤", "Soda Cans"], ["🫕", "Clean Foil"], ["🍾", "Metal Lids"]],
                    en: "Rinse food residue, crush cans to save volume, and place in the Dry Recyclable (Blue) bin or sell via an authorized kabadiwala / MRF.",
                    hi: "खाद्य अवशेष धो लें, जगह बचाने के लिए डिब्बों को दबा दें, और सूखे पुनर्चक्रण (नीले) डिब्बे में डालें या अधिकृत कबाड़ीवाले को दें।"
                },
                glass: {
                    bin: "Dry Recyclable (Blue Bin)",
                    fact: "Glass is 100% recyclable endlessly without losing purity or quality.",
                    stats: [["10 pts", "Eco-Points"], ["Blue Bin", "Stream"], ["Unbroken", "Care"]],
                    items: [["🫙", "Pickle Jars"], ["🍾", "Glass Bottles"], ["🧴", "Sauce Bottles"], ["🥛", "Drink Containers"]],
                    en: "Rinse carefully without breaking and place in the Dry Recyclable (Blue) bin.",
                    hi: "बिना तोड़े सावधानी से धोएं और नीले डिब्बे में रखें।"
                },
                trash: {
                    bin: "Residual / Special Care (Black/Red Bin)",
                    fact: "Keeping residual waste separate prevents contamination of clean recyclables.",
                    stats: [["5 pts", "Eco-Points"], ["Black/Red", "Stream"], ["Wrap Safe", "Rule"]],
                    items: [["🧻", "Soiled Tissues"], ["🩹", "Sanitary Items"], ["🥡", "Greasy Wrappers"], ["🍬", "Multi-layer Foil"]],
                    en: "Non-recyclable residual waste. Wrap securely and dispose of in the designated residual/sanitary stream per SWM Rules, 2026.",
                    hi: "गैर-पुनर्चक्रण योग्य कचरा। इसे सुरक्षित रूप से लपेटें और निर्धारित डिब्बे में डालें।"
                }
            };

            let selectedFile = null;
            let langMode = "both"; // both | en | hi
            let activeGuide = "plastic";

            const STORAGE_KEY = "ecosmart_kibo_progress_v1";

            function loadStats() {
                try {
                    const raw = localStorage.getItem(STORAGE_KEY);
                    return raw ? JSON.parse(raw) : { points: 0, scans: 0, recyclable: 0, history: [] };
                } catch {
                    return { points: 0, scans: 0, recyclable: 0, history: [] };
                }
            }

            function saveStats(stats) {
                try {
                    localStorage.setItem(STORAGE_KEY, JSON.stringify(stats));
                } catch {}
                renderProgress();
            }

            function renderProgress() {
                const s = loadStats();
                document.getElementById("topPoints").textContent = s.points;
                document.getElementById("progPoints").textContent = s.points;
                document.getElementById("progCount").textContent = s.scans;

                let rank = "Green Starter | Eco Explorer";
                if (s.points >= 100) rank = "Planet Champion | Zero-Waste Pro";
                else if (s.points >= 40) rank = "Eco Hero | Sorting Streak";
                else if (s.points >= 10) rank = "Green Buddy | Plastic-Free Hero";
                document.getElementById("progRank").textContent = rank;

                const recPct = s.scans > 0 ? Math.round((s.recyclable / s.scans) * 100) : 0;
                document.getElementById("progRecPct").textContent = recPct + "%";
                const circ = 201.06;
                document.getElementById("recRing").style.strokeDashoffset = circ - (circ * recPct) / 100;

                const list = document.getElementById("historyList");
                if (!s.history.length) {
                    list.innerHTML = `<div class="history-item"><div class="history-left"><strong>No scans yet</strong><span>Classify your first item to start your Eco-Flow!</span></div></div>`;
                } else {
                    list.innerHTML = s.history.map(item => `
                        <div class="history-item">
                            <div class="history-left">
                                <strong>${item.label} (${item.confidence}%)</strong>
                                <span>${item.stream} • ${item.time}</span>
                            </div>
                            <span class="history-pts">+${item.points} pts</span>
                        </div>
                    `).join("");
                }
            }

            function resetProgress() {
                localStorage.removeItem(STORAGE_KEY);
                renderProgress();
            }

            function switchTab(tab) {
                document.querySelectorAll(".screen").forEach(el => el.classList.remove("active"));
                document.querySelectorAll(".nav-btn").forEach(el => el.classList.remove("active"));
                document.getElementById("screen-" + tab).classList.add("active");
                document.getElementById("nav-" + tab).classList.add("active");
                document.querySelector(".content").scrollTop = 0;
            }

            function toggleLang() {
                langMode = langMode === "both" ? "en" : langMode === "en" ? "hi" : "both";
                const labels = { both: "EN / HI", en: "EN", hi: "HI" };
                document.getElementById("langBtn").textContent = labels[langMode];
                applyLangVisibility();
            }

            function applyLangVisibility() {
                const enBox = document.getElementById("guidanceEnBox");
                const hiBox = document.getElementById("guidanceHiBox");
                if (!enBox || !hiBox) return;
                enBox.style.display = (langMode === "both" || langMode === "en") ? "block" : "none";
                hiBox.style.display = (langMode === "both" || langMode === "hi") ? "block" : "none";
            }

            // Drag and Drop support
            const dropzone = document.getElementById("dropzone");
            dropzone.addEventListener("dragover", e => {
                e.preventDefault();
                dropzone.classList.add("dragover");
            });
            dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
            dropzone.addEventListener("drop", e => {
                e.preventDefault();
                dropzone.classList.remove("dragover");
                if (e.dataTransfer.files && e.dataTransfer.files[0]) {
                    setPreviewFile(e.dataTransfer.files[0]);
                }
            });

            function handleFileSelect(event) {
                const file = event.target.files[0];
                if (file) setPreviewFile(file);
            }

            function setPreviewFile(file) {
                selectedFile = file;
                const img = document.getElementById("previewImg");
                img.src = URL.createObjectURL(file);
                document.getElementById("previewBox").style.display = "block";
                document.getElementById("dropzone").style.display = "none";
                document.getElementById("resultWrapper").classList.remove("visible");
            }

            function clearSelection() {
                selectedFile = null;
                document.getElementById("fileInput").value = "";
                document.getElementById("previewBox").style.display = "none";
                document.getElementById("dropzone").style.display = "block";
                document.getElementById("resultWrapper").classList.remove("visible");
            }

            async function classifyWaste() {
                if (!selectedFile) {
                    document.getElementById("fileInput").click();
                    return;
                }
                const btn = document.getElementById("classifyBtn");
                const loading = document.getElementById("loadingCard");
                const resultWrapper = document.getElementById("resultWrapper");

                btn.disabled = true;
                loading.style.display = "block";
                resultWrapper.classList.remove("visible");

                try {
                    const formData = new FormData();
                    formData.append("file", selectedFile);

                    const res = await fetch("/predict", { method: "POST", body: formData });
                    if (!res.ok) throw new Error("Prediction failed");
                    const data = await res.json();

                    document.getElementById("resCategory").textContent = data.primary_label;
                    document.getElementById("resPoints").textContent = `+${data.eco_points_awarded} Eco-Points`;
                    document.getElementById("resConf").textContent = `${data.confidence}%`;
                    document.getElementById("resStream").textContent = data.swm_stream;
                    document.getElementById("resEn").textContent = data.guidance_en;
                    document.getElementById("resHi").textContent = data.guidance_hi;

                    // Animate confidence SVG ring
                    const circ = 201.06;
                    const offset = circ - (circ * Math.min(100, Math.max(0, data.confidence))) / 100;
                    document.getElementById("confRing").style.strokeDashoffset = offset;

                    // Confirmation banner if < 75%
                    const chip = document.getElementById("resultStatusChip");
                    const confirmAlert = document.getElementById("confirmAlert");
                    if (data.requires_user_confirmation) {
                        chip.textContent = "Check Closely";
                        confirmAlert.style.display = "block";
                    } else {
                        chip.textContent = "Nice One! Sorted";
                        confirmAlert.style.display = "none";
                    }

                    // Highlight matching bin
                    const binBlue = document.getElementById("binBlue");
                    const binResidual = document.getElementById("binResidual");
                    binBlue.className = "bin-card";
                    binResidual.className = "bin-card";
                    if (data.primary_label === "trash") {
                        binResidual.classList.add("selected-residual");
                    } else {
                        binBlue.classList.add("selected-blue");
                    }

                    // Alternatives chips
                    const altsBox = document.getElementById("resAlts");
                    altsBox.innerHTML = data.alternatives.map(a =>
                        `<span class="alt-chip">${a.label} (${a.confidence}%)</span>`
                    ).join("");

                    applyLangVisibility();
                    resultWrapper.classList.add("visible");

                    // Save Eco-Flow stats
                    const stats = loadStats();
                    stats.points += data.eco_points_awarded;
                    stats.scans += 1;
                    if (data.primary_label !== "trash") stats.recyclable += 1;
                    stats.history.unshift({
                        label: data.primary_label,
                        confidence: data.confidence,
                        stream: data.swm_stream,
                        points: data.eco_points_awarded,
                        time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
                    });
                    stats.history = stats.history.slice(0, 10);
                    saveStats(stats);
                } catch (err) {
                    alert("Could not classify image. Please try another photo.");
                } finally {
                    btn.disabled = false;
                    loading.style.display = "none";
                }
            }

            function renderGuide(cat) {
                activeGuide = cat;
                const tabs = Object.keys(GUIDE_DATA);
                document.getElementById("guideTabs").innerHTML = tabs.map(k =>
                    `<button class="cat-tab ${k === cat ? 'active' : ''}" onclick="renderGuide('${k}')">${k}</button>`
                ).join("");

                const g = GUIDE_DATA[cat];
                document.getElementById("guideCallout").innerHTML = `
                    <h3>Small Actions. Big Planet Impact</h3>
                    <p style="font-size:12.5px; line-height:1.45; opacity:0.95;">${g.fact}</p>
                    <div class="impact-stats">
                        ${g.stats.map(s => `<div class="impact-stat"><strong>${s[0]}</strong><span>${s[1]}</span></div>`).join("")}
                    </div>
                `;

                document.getElementById("guideTiles").innerHTML = g.items.map(it =>
                    `<div class="item-tile"><span class="tile-emoji">${it[0]}</span><span>${it[1]}</span></div>`
                ).join("");

                document.getElementById("guideRuleCard").innerHTML = `
                    <div class="detail-header">
                        <h3 style="text-transform:capitalize;">${cat} Disposal Rule</h3>
                        <span class="stream-pill">${g.bin}</span>
                    </div>
                    <div class="guidance-block"><strong>English</strong>${g.en}</div>
                    <div class="guidance-block" style="margin-bottom:0;"><strong>हिन्दी</strong>${g.hi}</div>
                `;
            }

            // Initialize UI
            renderGuide(activeGuide);
            renderProgress();
        </script>
    </body>
    </html>
    """

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    return classifier.predict_from_bytes(image_bytes, use_tta=True)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)