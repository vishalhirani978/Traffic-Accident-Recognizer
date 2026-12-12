import argparse
import ast
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

from config import MODEL, DEVICE
from tracking import resolve_device


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_data_yaml(yaml_path):
    """Parse key fields (path, train, val, nc, names) from a YOLO data.yaml file."""
    path = Path(yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")

    data = {}
    current_key = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue

        stripped = line.strip()
        if stripped.startswith("- ") and current_key == "names":
            data.setdefault("names", []).append(stripped[2:].strip().strip("'\""))
            continue

        if ":" in line and not line.startswith(" "):
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip()
            current_key = key

            if not val:
                if key == "names":
                    data["names"] = []
                continue

            if val.startswith("[") and val.endswith("]"):
                data[key] = ast.literal_eval(val)
            elif val.isdigit():
                data[key] = int(val)
            else:
                data[key] = val.strip("'\"")
        elif ":" in stripped and line.startswith(" ") and current_key == "names":
            idx_str, name_val = stripped.split(":", 1)
            if not isinstance(data.get("names"), dict):
                data["names"] = {}
            data["names"][int(idx_str.strip())] = name_val.strip().strip("'\"")

    return data


def _resolve_split_dir(base_dir, split_value):
    split_path = Path(split_value)
    if split_path.is_absolute():
        return split_path
    candidate = base_dir / split_path
    if candidate.exists():
        return candidate
    return candidate


def _find_label_dir(images_dir):
    parts = list(images_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        return Path(*parts)
    return images_dir.parent / "labels"


def validate_yolo_dataset(yaml_path):
    """Validate YOLO detection dataset structure, bounding-box format, and class IDs."""
    yaml_file = Path(yaml_path).resolve()
    data = parse_data_yaml(yaml_file)

    base_dir = yaml_file.parent
    if "path" in data:
        raw_base = Path(data["path"])
        base_dir = raw_base if raw_base.is_absolute() else (yaml_file.parent / raw_base).resolve()

    names = data.get("names", [])
    if isinstance(names, dict):
        nc = data.get("nc", len(names))
        class_lookup = names
    else:
        nc = data.get("nc", len(names))
        class_lookup = {i: name for i, name in enumerate(names)}

    if nc <= 0:
        raise ValueError("Dataset YAML must define 'nc' or 'names' with at least 1 class.")

    errors = []
    warnings = []
    class_counts = Counter()
    total_images = 0

    for split_name in ("train", "val"):
        if split_name not in data:
            errors.append(f"Missing '{split_name}' entry in {yaml_file}.")
            continue

        img_dir = _resolve_split_dir(base_dir, data[split_name])
        if not img_dir.is_dir():
            errors.append(f"Missing {split_name} images directory: {img_dir}")
            continue

        lbl_dir = _find_label_dir(img_dir)
        if not lbl_dir.is_dir():
            errors.append(f"Missing {split_name} labels directory: {lbl_dir}")
            continue

        images = [p for p in img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        if not images:
            errors.append(f"No images found in {img_dir}")
            continue

        total_images += len(images)
        for img_path in images:
            rel = img_path.relative_to(img_dir)
            lbl_path = (lbl_dir / rel).with_suffix(".txt")
            if not lbl_path.exists():
                warnings.append(f"No label file (background image?) for {img_path.name}")
                continue

            for line_no, raw in enumerate(lbl_path.read_text(encoding="utf-8").splitlines(), 1):
                raw = raw.strip()
                if not raw:
                    continue
                tokens = raw.split()
                if len(tokens) != 5:
                    errors.append(
                        f"{lbl_path}:{line_no} expected 5 values (class cx cy w h), got {len(tokens)}"
                    )
                    continue

                try:
                    cls_id = int(tokens[0])
                    cx, cy, w, h = map(float, tokens[1:])
                except ValueError:
                    errors.append(f"{lbl_path}:{line_no} non-numeric label values: {raw}")
                    continue

                if cls_id < 0 or cls_id >= nc:
                    errors.append(
                        f"{lbl_path}:{line_no} class_id {cls_id} out of range [0, {nc - 1}]"
                    )
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    errors.append(
                        f"{lbl_path}:{line_no} normalized box out of bounds: {cx} {cy} {w} {h}"
                    )
                class_counts[cls_id] += 1

    print(f"Dataset summary for {yaml_file}:")
    print(f"  Images checked: {total_images}")
    print(f"  Classes (nc={nc}): {class_lookup}")
    print(
        "  Label counts:",
        {class_lookup.get(cid, cid): count for cid, count in sorted(class_counts.items())},
    )
    if warnings:
        print(f"  Warnings ({len(warnings)}): showing up to 5 -> {warnings[:5]}")
    if errors:
        print(f"  Errors ({len(errors)}): showing up to 10:")
        for err in errors[:10]:
            print("   -", err)

    return len(errors) == 0, errors


def main():
    parser = argparse.ArgumentParser(
        description="Validate a YOLO accident/local-vehicle dataset and fine-tune YOLO26"
    )
    parser.add_argument("--data", required=True, help="Path to dataset data.yaml")
    parser.add_argument("--model", default=MODEL, help="Base YOLO weights (default from config.py)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size (default: 640)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--device", default=DEVICE, help="Device: auto, cpu, or 0")
    parser.add_argument("--project", default="runs/accident", help="Output training project dir")
    parser.add_argument("--name", default="yolo26_accident", help="Run name")
    parser.add_argument("--check-only", action="store_true", help="Only validate dataset format")
    args = parser.parse_args()

    valid, _ = validate_yolo_dataset(args.data)
    if not valid:
        raise SystemExit("Dataset validation failed. Fix the label errors above before training.")

    print("Dataset validation passed.")
    if args.check_only:
        return

    resolved_device = resolve_device(args.device)
    print(f"Starting YOLO fine-tuning on device={resolved_device}...")
    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=resolved_device,
        project=args.project,
        name=args.name,
    )
    save_dir = getattr(results, "save_dir", f"{args.project}/{args.name}")
    print(f"Training complete. Best weights saved under: {save_dir}/weights/best.pt")
    print("Set CONFIRMATION_MODEL_PATH in config.py and ENABLE_CONFIRMATION_MODEL = True to use it.")


if __name__ == "__main__":
    main()
