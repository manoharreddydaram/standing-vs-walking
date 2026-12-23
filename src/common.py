"""Shared pieces: model building, image preprocessing, checkpoint loading."""
import cv2
import numpy as np
import timm
import torch

CLASSES = ["standing", "walking"]
SIZE = 224
CROP_PAD = 0.12  # context kept around the person box, as a fraction of its height
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# tune: "all" = whole network, "head" = linear head only, int n = last n transformer blocks + head
MODELS = {
    "convnext": dict(name="convnext_tiny.fb_in22k_ft_in1k", tune="all", epochs=15, lr=5e-5, head_lr=1e-3, kw={}),
    "dinov2_head": dict(name="vit_small_patch14_dinov2.lvd142m", tune="head", epochs=40, lr=0.0, head_lr=2e-3, kw={"img_size": SIZE}),
    "dinov2_ft": dict(name="vit_small_patch14_dinov2.lvd142m", tune=4, epochs=15, lr=2e-5, head_lr=1e-3, kw={"img_size": SIZE}),
}


def build_model(key, pretrained=True):
    spec = MODELS[key]
    model = timm.create_model(spec["name"], pretrained=pretrained, num_classes=2, **spec["kw"])
    if spec["tune"] != "all":
        for p in model.parameters(): p.requires_grad = False
        parts = [model.get_classifier()]
        if spec["tune"] != "head": parts += [*model.blocks[-spec["tune"]:], model.norm]
        for m in parts:
            for p in m.parameters(): p.requires_grad = True
    return model


def letterbox(img_bgr):
    """Resize without distortion and pad to a square, so body proportions stay true."""
    h, w = img_bgr.shape[:2]
    s = SIZE / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    img = cv2.resize(img_bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)
    out = np.full((SIZE, SIZE, 3), 114, np.uint8)
    y, x = (SIZE - img.shape[0]) // 2, (SIZE - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def crop_person(frame, box):
    x1, y1, x2, y2 = box
    p = CROP_PAD * (y2 - y1)
    return frame[max(0, int(y1 - p)):int(y2 + p), max(0, int(x1 - p)):int(x2 + p)]


def to_tensor(img_rgb):
    return (torch.from_numpy(img_rgb.copy()).permute(2, 0, 1).float() / 255 - MEAN) / STD


def walking_prob(model, x):
    """Average of the image and its mirror image."""
    return (model(x).float().softmax(1)[:, 1] + model(x.flip(3)).float().softmax(1)[:, 1]) / 2


def save_checkpoint(models, path):
    torch.save({"classes": CLASSES, "models": {k: m.state_dict() for k, m in models.items()}}, path)


def load_checkpoint(path, device):
    ck, out = torch.load(path, map_location="cpu", weights_only=True), []
    for key, state in ck["models"].items():
        m = build_model(key, pretrained=False)
        m.load_state_dict(state)
        out.append(m.to(device).eval())
    return out


@torch.no_grad()
def predict_walking(models, images_bgr, device):
    """Probability of 'walking' for a list of person crops, averaged over the models."""
    x = torch.stack([to_tensor(letterbox(i)) for i in images_bgr]).to(device)
    with torch.autocast(device, dtype=torch.float16 if device == "cuda" else torch.bfloat16, enabled=device == "cuda"):
        return torch.stack([walking_prob(m, x) for m in models]).mean(0).cpu().numpy()
