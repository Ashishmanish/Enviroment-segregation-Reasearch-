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
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>EcoSmart Waste Classifier (TAR-Net v3)</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 620px; margin: 40px auto; padding: 20px; }
            .card { border: 1px solid #ddd; border-radius: 10px; padding: 20px; margin-top: 20px; background: #f9fafb; }
            button { background: #16a34a; color: white; border: none; padding: 10px 18px; border-radius: 6px; cursor: pointer; font-size: 16px; }
            img { max-width: 240px; border-radius: 8px; margin-top: 12px; display: none; }
        </style>
    </head>
    <body>
        <h2>EcoSmart Waste Segregation (TAR-Net v3)</h2>
        <input type="file" id="fileInput" accept="image/*" onchange="previewImg(event)" />
        <button onclick="classify()">Classify Waste</button>
        <div><img id="preview" /></div>
        <div id="result" class="card" style="display:none;"></div>

        <script>
            function previewImg(event) {
                const img = document.getElementById('preview');
                img.src = URL.createObjectURL(event.target.files[0]);
                img.style.display = 'block';
            }
            async function classify() {
                const file = document.getElementById('fileInput').files[0];
                if (!file) return alert("Please select an image first.");
                const formData = new FormData();
                formData.append("file", file);

                const res = await fetch("/predict", { method: "POST", body: formData });
                const data = await res.json();
                const alts = data.alternatives.map(a => `${a.label} (${a.confidence}%)`).join(', ');
                const box = document.getElementById("result");
                box.style.display = "block";
                box.innerHTML = `
                    <h3>Category: ${data.primary_label.toUpperCase()} (${data.confidence}%)</h3>
                    <p><b>Bin / Stream:</b> ${data.swm_stream}</p>
                    <p><b>English:</b> ${data.guidance_en}</p>
                    <p><b>Hindi:</b> ${data.guidance_hi}</p>
                    <p><b>Alternatives:</b> ${alts}</p>
                    <p><b>Eco-Points Earned:</b> +${data.eco_points_awarded}</p>
                `;
            }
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