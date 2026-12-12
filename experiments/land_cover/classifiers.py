from pathlib import Path

import torch
from torchvision.models import resnet18

from experiment_utils import ARMS

MODEL_DIR = Path(__file__).resolve().parent / "models"


def loadRetrained(arm, seed, device="cpu"):
    #Each input method has its own classifier for each training seed
    if arm not in ARMS:
        raise ValueError(f"Unknown input method: {arm}")
    path = MODEL_DIR / f"seed_{seed}" / f"{arm}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Classifier weights not found: {path}")

    model = resnet18(weights=None, num_classes=19)
    model.conv1 = torch.nn.Conv2d(10, 64, 7, 2, 3, bias=False)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval()


def loadFrozen(device="cpu"):
    #published model uses ResNet-50 with ten input bands
    import timm
    from safetensors.torch import load_file

    path = MODEL_DIR / "frozen_resnet50" / "model.safetensors"
    model = timm.create_model(
        "resnet50", pretrained=False, in_chans=10, num_classes=19,
        drop_rate=0.15, drop_path_rate=0.15,
    )
    weights = load_file(str(path), device="cpu")
    prefix = "model.vision_encoder."
    if any(not name.startswith(prefix) for name in weights):
        raise ValueError("The frozen checkpoint contains unexpected weights")
    weights = {name[len(prefix):]: value for name, value in weights.items()}
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def predict(model, inputs, device="cpu"):
    #Classes are independent, each output gets own sigmoid prob
    with torch.inference_mode():
        images = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        return torch.sigmoid(model(images)).cpu().numpy()
