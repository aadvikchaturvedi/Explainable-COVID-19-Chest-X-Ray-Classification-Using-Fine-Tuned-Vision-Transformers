"""
explainable_model.py
====================
Faithfulness evaluation of three saliency methods for the fine-tuned DeiT-base
COVID-19 classifier:

  - Attention rollout (Abnar & Zuidema, 2020), ViT-native
  - GradCAM on the last transformer block
  - Input gradient (vanilla saliency)

plus a random pixel order as the baseline each method should beat.

For a seeded random sample of test images it reports entropy, deletion AUC,
insertion AUC and AOPC per method, and draws example overlays and the average
deletion/insertion curves.

Requires the fine-tuned checkpoint (deit_best.pth, produced by train.py). The
script refuses to run without it: an ImageNet backbone with a random 3-class
head gives meaningless explanations.

    python explainable_model.py                    # 100 random test images
    python explainable_model.py --num-images 435   # the whole test split
"""

import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

from xai_evaluation import (
    attention_rollout,
    calculate_entropy,
    deletion_insertion_aopc,
    input_gradient,
    random_order,
)

DATA_ROOT = "COVID_19_dataset"
CKPT_PATH = "deit_best.pth"
NUM_CLASSES = 3
IMG_SIZE = 224
CLASS_NAMES = ["COVID", "Normal", "Viral Pneumonia"]
METHODS = ["attention_rollout", "gradcam", "input_gradient", "random"]
METRICS = ["entropy", "deletion_auc", "insertion_auc", "aopc"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=CKPT_PATH)
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--num-images", type=int, default=100,
                    help="seeded random sample of the test split (default 100)")
    ap.add_argument("--steps", type=int, default=20, help="deletion/insertion steps")
    ap.add_argument("--examples", type=int, default=6, help="rows in the overlay figure")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(path, device):
    import timm

    if not os.path.exists(path):
        sys.exit(f"Checkpoint {path!r} not found. Train with train.py first: "
                 "explanations of an untrained classification head are meaningless.")
    model = timm.create_model("deit_base_patch16_224", pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def reshape_transform(tensor, height=14, width=14):
    # (B, 1 + 196, dim) -> (B, dim, 14, 14), dropping the CLS token
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2)


def summarise(results):
    summary = {}
    for m in METHODS:
        summary[m] = {}
        for k in METRICS:
            vals = [r[f"{m}_{k}"] for r in results if r.get(f"{m}_{k}") is not None]
            if vals:
                summary[m][k] = {"mean": round(float(np.mean(vals)), 4),
                                 "std": round(float(np.std(vals)), 4)}
    return summary


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from torchvision import datasets, transforms

    device = pick_device()
    model = load_model(args.checkpoint, device)
    print(f"Model loaded from {args.checkpoint} on {device}")

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_dataset = datasets.ImageFolder(os.path.join(args.data_root, "test"), tf)
    n = min(args.num_images, len(test_dataset))
    selected = sorted(random.sample(range(len(test_dataset)), n))
    print(f"Evaluating {n} of {len(test_dataset)} test images (seed {args.seed})")

    cam = GradCAM(model=model, target_layers=[model.blocks[-1].norm1],
                  reshape_transform=reshape_transform)

    results, curves, examples = [], {m: {"del": [], "ins": []} for m in METHODS}, []
    for count, idx in enumerate(selected, 1):
        path, true_label = test_dataset.samples[idx]
        image = test_dataset[idx][0].to(device)
        with torch.no_grad():
            probs = torch.softmax(model(image.unsqueeze(0)), 1)[0]
        pred = int(probs.argmax())

        maps = {
            "attention_rollout": attention_rollout(model, image),
            "gradcam": cam(input_tensor=image.unsqueeze(0), targets=[ClassifierOutputTarget(pred)])[0],
            "input_gradient": input_gradient(model, image, pred),
        }
        row = {
            "image": os.path.basename(path),
            "true_class": CLASS_NAMES[true_label],
            "predicted_class": CLASS_NAMES[pred],
            "confidence": round(float(probs[pred]), 4),
            "correct": pred == true_label,
        }
        for name, heat in list(maps.items()) + [("random", None)]:
            order = random_order(IMG_SIZE * IMG_SIZE, seed=args.seed + idx) if name == "random" else None
            m = deletion_insertion_aopc(model, image, heat, device, target_class=pred,
                                        steps=args.steps, order=order)
            row[f"{name}_entropy"] = round(calculate_entropy(heat), 4) if heat is not None else None
            row[f"{name}_deletion_auc"] = round(m["deletion_auc"], 4)
            row[f"{name}_insertion_auc"] = round(m["insertion_auc"], 4)
            row[f"{name}_aopc"] = round(m["aopc"], 4)
            curves[name]["del"].append(m["deletion_curve"])
            curves[name]["ins"].append(m["insertion_curve"])
        results.append(row)
        if len(examples) < args.examples:
            examples.append((path, row, maps))
        print(f"  [{count}/{n}] {row['image']}: {row['predicted_class']} ({row['confidence']:.2f})", flush=True)

    summary = summarise(results)
    accuracy = sum(r["correct"] for r in results) / len(results)
    out = {
        "model": "deit_base_patch16_224",
        "checkpoint": args.checkpoint,
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "num_images": len(results),
        "seed": args.seed,
        "steps": args.steps,
        "accuracy_on_sample": round(accuracy, 4),
        "notes": "AUCs by trapezoid rule over the fraction of pixels changed; removed pixels set to "
                 "0 in normalised space (dataset mean colour). Lower deletion AUC, higher insertion AUC "
                 "and higher AOPC than 'random' indicate a faithful map.",
        "method_summary": summary,
        "per_image_results": results,
    }
    with open("explainability_results.json", "w") as f:
        json.dump(out, f, indent=2)
    with open("explainability_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    with open("explainability_results.txt", "w") as f:
        f.write(f"Explainability faithfulness, DeiT-base, {len(results)} test images "
                f"(seed {args.seed}, {args.steps} steps); accuracy on sample {accuracy:.4f}\n\n")
        f.write(f"{'Method':<20}" + "".join(f"{k:>18}" for k in METRICS) + "\n")
        for name, s in summary.items():
            f.write(f"{name:<20}" + "".join(
                f"{s[k]['mean']:>11.4f} ±{s[k]['std']:.3f}" if k in s else f"{'n/a':>18}" for k in METRICS) + "\n")
    print(open("explainability_results.txt").read())

    plot(examples, curves, args.steps)


def plot(examples, curves, steps):
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    cols = ["attention_rollout", "gradcam", "input_gradient"]
    fig, axes = plt.subplots(len(examples), 4, figsize=(16, 4 * len(examples)), squeeze=False)
    for r, (path, row, maps) in enumerate(examples):
        rgb = np.asarray(Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255
        axes[r][0].imshow(rgb)
        axes[r][0].set_title(f"true {row['true_class']} / pred {row['predicted_class']} "
                             f"({row['confidence']:.2f})", color="green" if row["correct"] else "red", fontsize=9)
        for c, name in enumerate(cols, 1):
            heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * maps[name]), cv2.COLORMAP_JET),
                                cv2.COLOR_BGR2RGB) / 255
            axes[r][c].imshow(np.clip(0.5 * rgb + 0.5 * heat, 0, 1))
            axes[r][c].set_title(name.replace("_", " "), fontsize=9)
        for ax in axes[r]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig("explainability_comparison.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    x = np.linspace(0, 100, steps + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in METHODS:
        a1.plot(x, np.mean(curves[name]["del"], 0), label=name.replace("_", " "))
        a2.plot(x, np.mean(curves[name]["ins"], 0), label=name.replace("_", " "))
    a1.set(title="Deletion (lower is better)", xlabel="% pixels removed", ylabel="P(predicted class)")
    a2.set(title="Insertion (higher is better)", xlabel="% pixels revealed", ylabel="P(predicted class)")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend()
    plt.tight_layout()
    plt.savefig("explainability_curves.png", dpi=150)
    plt.close(fig)
    print("Saved explainability_comparison.png, explainability_curves.png, explainability_results.{json,csv,txt}")


if __name__ == "__main__":
    main()
