"""
Gauseva Cattle Disease Screening Inference Service (FastAPI + PyTorch)
Supports MobileNetV3-Small, MobileNetV3-Large (transfer learning), and legacy CattleDiseaseCNN checkpoints.
"""

import base64
import io
import json
import urllib.request
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from torchvision import models

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "ai_service" / "models" / "cattle_disease_model.pth"
TABULAR_MODEL_PATH = ROOT_DIR / "ai_service" / "models" / "cattle_health_tabular_model.joblib"
LABEL_MAP_PATH = ROOT_DIR / "dataset" / "metadata" / "label_mapping.json"
MANIFEST_PATH = ROOT_DIR / "dataset" / "metadata" / "dataset_manifest.json"
TABULAR_EVAL_PATH = ROOT_DIR / "dataset" / "metadata" / "tabular_evaluation_report.json"

IMAGE_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CONFIDENCE_THRESHOLD = 0.60
DEFAULT_TABULAR_CONFIDENCE_THRESHOLD = 0.30
AMBIGUITY_MARGIN = 0.08


class CattleDiseaseCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_mobilenetv3(num_classes: int, arch: str = "mobilenet_v3_small") -> nn.Module:
    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
    else:
        model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


class PredictRequest(BaseModel):
    imageUrl: str
    animalType: str = "cow"
    animalIdTag: str = "Cattle Tag"
    symptoms: str = ""


class TabularPredictRequest(BaseModel):
    cattle_type: Optional[str] = "Cattle"
    age_months: Optional[float] = None
    body_temperature_c: Optional[float] = None
    appetite: Optional[str] = "Unknown"
    milk_production: Optional[str] = "Unknown"
    rumination: Optional[str] = "Unknown"
    fever: Optional[str] = "Unknown"
    skin_lesions: Optional[str] = "Unknown"
    udder_swelling: Optional[str] = "Unknown"
    abnormal_milk: Optional[str] = "Unknown"
    lameness: Optional[str] = "Unknown"
    mouth_lesions: Optional[str] = "Unknown"
    salivation: Optional[str] = "Unknown"
    nasal_discharge: Optional[str] = "Unknown"
    diarrhea: Optional[str] = "Unknown"
    respiratory_distress: Optional[str] = "Unknown"
    abdominal_pain: Optional[str] = "Unknown"
    lethargy_weakness: Optional[str] = "Unknown"
    jaundice: Optional[str] = "Unknown"
    dehydration: Optional[str] = "Unknown"
    ketosis_acetone: Optional[str] = "Unknown"
    swollen_tongue: Optional[str] = "Unknown"
    reproductive_issues: Optional[str] = "Unknown"
    neurological_signs: Optional[str] = "Unknown"
    eye_lacrimation: Optional[str] = "Unknown"
    blood_loss_anaemia: Optional[str] = "Unknown"


app = FastAPI(title="Gauseva Cattle Disease AI Service", version="2.0.0")

_model = None
_classes = []
_model_version = "untrained"
_tabular_bundle = None


def load_model():
    global _model, _classes, _model_version, _tabular_bundle
    if MODEL_PATH.exists():
        try:
            ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
            _classes = ckpt["classes"]
            _model_version = ckpt.get("model_version", "gauseva-cattle-v1.0")
            arch = ckpt.get("arch", "cnn")

            if arch in {"mobilenet_v3_small", "mobilenet_v3_large"}:
                m = build_mobilenetv3(num_classes=len(_classes), arch=arch)
            else:
                m = CattleDiseaseCNN(num_classes=len(_classes))

            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            _model = m
            print(f"[AI Service] Loaded image model: {_model_version} (arch={arch}, classes={_classes})")
        except Exception as exc:
            print(f"[AI Service] Failed to load image model: {exc}")
            _model = None

    if TABULAR_MODEL_PATH.exists():
        try:
            _tabular_bundle = joblib.load(TABULAR_MODEL_PATH)
            print(f"[AI Service] Loaded tabular model: {_tabular_bundle.get('model_version')}")
        except Exception as exc:
            print(f"[AI Service] Failed to load tabular model: {exc}")
            _tabular_bundle = None


load_model()


def decode_image(image_url: str) -> Image.Image:
    if image_url.startswith("data:image/"):
        _, b64_data = image_url.split(",", 1)
        raw = base64.b64decode(b64_data)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if image_url.startswith("http://") or image_url.startswith("https://"):
        req = urllib.request.Request(image_url, headers={"User-Agent": "Gauseva-AI-Service/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return Image.open(io.BytesIO(resp.read())).convert("RGB")
    raise ValueError("Unsupported imageUrl format for AI inference.")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "modelLoaded": _model is not None,
        "modelVersion": _model_version,
        "classes": _classes,
        "tabularModelLoaded": _tabular_bundle is not None,
        "tabularModelVersion": _tabular_bundle.get("model_version") if _tabular_bundle else None,
        "tabularClasses": _tabular_bundle.get("classes", []) if _tabular_bundle else [],
    }


@app.get("/model-info")
def model_info():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    tabular_eval = json.loads(TABULAR_EVAL_PATH.read_text(encoding="utf-8")) if TABULAR_EVAL_PATH.exists() else None
    return {
        "modelLoaded": _model is not None,
        "modelVersion": _model_version,
        "classes": _classes,
        "tabularModelLoaded": _tabular_bundle is not None,
        "tabularModelVersion": _tabular_bundle.get("model_version") if _tabular_bundle else None,
        "tabularEvaluation": tabular_eval,
        "manifest": manifest,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Trained PyTorch checkpoint not found. Download dataset and run dataset/scripts/train_model.py first.",
        )

    try:
        img = decode_image(req.imageUrl)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image input: {exc}")

    resized = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)

    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

    top_idx = int(np.argmax(probs))
    top_prob = float(probs[top_idx])
    top_class = _classes[top_idx]

    label_map = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8")) if LABEL_MAP_PATH.exists() else {}
    meta = label_map.get(top_class, {})

    if top_prob < CONFIDENCE_THRESHOLD:
        return {
            "condition": "Inconclusive — Veterinary Examination Recommended",
            "confidence": round(top_prob * 100),
            "symptoms": req.symptoms or "Visual indicators are below automated confidence threshold.",
            "recommendations": "Automated image screening is inconclusive. Please consult a licensed veterinarian for a physical clinical examination.",
            "veterinarianRecommended": True,
            "isInconclusive": True,
            "modelVersion": _model_version,
            "datasetVersion": "1.0.0",
            "inferenceSource": "pytorch_model",
        }

    return {
        "condition": meta.get("displayName", top_class.replace("_", " ").title()),
        "confidence": round(top_prob * 100),
        "symptoms": meta.get("visualIndicators", req.symptoms),
        "recommendations": meta.get(
            "recommendations",
            "Preliminary screening completed. Please consult a licensed veterinarian for confirmation.",
        ),
       "veterinarianRecommended": bool(meta.get("veterinarianRecommended", True)),
    }