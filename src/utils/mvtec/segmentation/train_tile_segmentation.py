"""
Train YOLOv8-Seg for MVTec AD Tile defects.

Mục tiêu:
- Phân vùng vùng lỗi thật trên bề mặt Tile.
- Chỉ dùng 1 lớp: tile_defect.
- Không phân loại chi tiết crack/oil/rough/...
- Tự validation sau khi train.
- Tự copy best.pt sang models/tile/seg_weights/best.pt.

Cấu trúc mặc định:
    models/tile/seg_dataset/data.yaml
    yolov8n-seg.pt

Kết quả:
    models/tile/seg_train_logs/<run_name>/weights/best.pt
    models/tile/seg_weights/best.pt

Chạy:
    python train_tile_segmentation.py

Ví dụ tăng chất lượng cho vết lỗi nhỏ:
    python train_tile_segmentation.py --imgsz 960 --epochs 200 --batch 4

Tiếp tục lần train bị gián đoạn:
    python train_tile_segmentation.py --resume models/tile/seg_train_logs/train_real_mask/weights/last.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_project_root(start: Path) -> Path:
    """
    Tìm thư mục gốc dự án dựa trên sự tồn tại của models/ hoặc src/.

    Nếu file được đặt trong:
        src/utils/mvtec/segmentation/
    hàm vẫn tự tìm được thư mục gốc dự án.
    """
    start = start.resolve()

    for candidate in [start, *start.parents]:
        has_models = (candidate / "models").exists()
        has_src = (candidate / "src").exists()

        if has_models and has_src:
            return candidate

    # Khi chạy file từ thư mục gốc dự án.
    cwd = Path.cwd().resolve()
    if (cwd / "models").exists():
        return cwd

    return cwd


def resolve_project_path(project_root: Path, value: str | Path) -> Path:
    """Chuyển đường dẫn tương đối thành đường dẫn tuyệt đối theo project root."""
    path = Path(value).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (project_root / path).resolve()


def resolve_model_reference(project_root: Path, model_value: str) -> str:
    """
    Nếu model tồn tại trong project thì trả đường dẫn tuyệt đối.
    Nếu không tồn tại, giữ nguyên tên để Ultralytics có thể tự tải pretrained model.
    """
    local_model = resolve_project_path(project_root, model_value)

    if local_model.exists():
        return str(local_model)

    return model_value


def select_device(device_arg: str) -> int | str:
    """Tự chọn CUDA, MPS hoặc CPU."""
    value = device_arg.strip().lower()

    if value != "auto":
        if value.lstrip("-").isdigit():
            return int(value)
        return value

    if torch.cuda.is_available():
        return 0

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"

    return "cpu"


def list_images(folder: Path) -> list[Path]:
    """Lấy danh sách ảnh trong một thư mục."""
    if not folder.exists():
        return []

    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def inspect_dataset(data_yaml: Path) -> dict[str, Any]:
    """
    Kiểm tra cấu trúc dataset segmentation và đếm label có mask thật.
    """
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Không tìm thấy data.yaml:\n{data_yaml}\n"
            "Hãy chạy file convert MVTec Tile sang YOLO segmentation trước."
        )

    with data_yaml.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    names = config.get("names", {})
    dataset_base = data_yaml.parent

    configured_path = config.get("path")
    if configured_path:
        configured_path = Path(str(configured_path))
        if configured_path.is_absolute():
            dataset_base = configured_path
        else:
            dataset_base = (data_yaml.parent / configured_path).resolve()

    images_train = dataset_base / "images" / "train"
    images_val = dataset_base / "images" / "val"
    labels_train = dataset_base / "labels" / "train"
    labels_val = dataset_base / "labels" / "val"

    required_folders = [
        images_train,
        images_val,
        labels_train,
        labels_val,
    ]

    missing = [str(folder) for folder in required_folders if not folder.exists()]
    if missing:
        raise FileNotFoundError(
            "Dataset segmentation thiếu các thư mục sau:\n- "
            + "\n- ".join(missing)
        )

    train_images = list_images(images_train)
    val_images = list_images(images_val)

    train_labels = sorted(labels_train.glob("*.txt"))
    val_labels = sorted(labels_val.glob("*.txt"))

    train_nonempty = sum(
        1
        for label in train_labels
        if label.read_text(encoding="utf-8").strip()
    )
    val_nonempty = sum(
        1
        for label in val_labels
        if label.read_text(encoding="utf-8").strip()
    )

    if not train_images:
        raise ValueError(f"Không có ảnh train trong: {images_train}")

    if not val_images:
        raise ValueError(f"Không có ảnh validation trong: {images_val}")

    if train_nonempty == 0:
        raise ValueError(
            "Không có label segmentation train nào chứa polygon. "
            "Không thể train mask thật."
        )

    if val_nonempty == 0:
        raise ValueError(
            "Không có label segmentation validation nào chứa polygon."
        )

    train_positive_ratio = train_nonempty / max(len(train_images), 1)
    val_positive_ratio = val_nonempty / max(len(val_images), 1)

    return {
        "names": names,
        "dataset_base": str(dataset_base),
        "train_images": len(train_images),
        "val_images": len(val_images),
        "train_labels": len(train_labels),
        "val_labels": len(val_labels),
        "train_nonempty_labels": train_nonempty,
        "val_nonempty_labels": val_nonempty,
        "train_positive_ratio": round(train_positive_ratio, 4),
        "val_positive_ratio": round(val_positive_ratio, 4),
    }


def print_dataset_summary(summary: dict[str, Any], product: str = "tile") -> None:
    """In tóm tắt dataset trước khi train."""
    print("\n" + "=" * 65)
    print(f"{product.upper()} SEGMENTATION DATASET")
    print("=" * 65)
    print("Classes:", summary["names"])
    print("Dataset:", summary["dataset_base"])
    print(
        "Train:",
        summary["train_images"],
        "ảnh |",
        summary["train_nonempty_labels"],
        "label có mask",
    )
    print(
        "Validation:",
        summary["val_images"],
        "ảnh |",
        summary["val_nonempty_labels"],
        "label có mask",
    )
    print(
        "Tỷ lệ ảnh lỗi train:",
        f'{summary["train_positive_ratio"] * 100:.1f}%',
    )
    print(
        "Tỷ lệ ảnh lỗi validation:",
        f'{summary["val_positive_ratio"] * 100:.1f}%',
    )

    if summary["train_positive_ratio"] < 0.25:
        print(
            "\nCẢNH BÁO: Dataset train có quá ít ảnh chứa mask lỗi. "
            "Model có thể học thiên về dự đoán không có lỗi."
        )

    print("=" * 65 + "\n")


def safe_json_value(value: Any) -> Any:
    """Chuyển dữ liệu metrics thành dạng ghi được vào JSON."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    if isinstance(value, dict):
        return {
            str(key): safe_json_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [safe_json_value(item) for item in value]

    return str(value)


def copy_weights(save_dir: Path, destination_dir: Path) -> dict[str, str]:
    """Copy best.pt và last.pt sang thư mục dùng cho ứng dụng web."""
    weights_dir = save_dir / "weights"
    best_source = weights_dir / "best.pt"
    last_source = weights_dir / "last.pt"

    if not best_source.exists():
        raise FileNotFoundError(
            f"Train xong nhưng không tìm thấy best.pt tại:\n{best_source}"
        )

    destination_dir.mkdir(parents=True, exist_ok=True)

    best_destination = destination_dir / "best.pt"
    shutil.copy2(best_source, best_destination)

    copied = {
        "best_source": str(best_source),
        "best_destination": str(best_destination),
    }

    if last_source.exists():
        last_destination = destination_dir / "last.pt"
        shutil.copy2(last_source, last_destination)
        copied["last_source"] = str(last_source)
        copied["last_destination"] = str(last_destination)

    return copied


def train(args: argparse.Namespace) -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = (
        resolve_project_path(Path.cwd(), args.root)
        if args.root
        else find_project_root(script_dir)
    )

    data_yaml = resolve_project_path(project_root, args.data)
    project_dir = resolve_project_path(project_root, args.project)
    export_dir = resolve_project_path(project_root, args.export_dir)
    device = select_device(args.device)

    print("Project root:", project_root)
    print("Device:", device)

    dataset_summary = inspect_dataset(data_yaml)
    print_dataset_summary(dataset_summary, args.product)

    # Resume đúng optimizer, learning-rate scheduler và epoch cũ.
    if args.resume:
        resume_path = resolve_project_path(project_root, args.resume)

        if not resume_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint resume:\n{resume_path}"
            )

        print("Tiếp tục train từ:", resume_path)
        model = YOLO(str(resume_path))
        model.train(resume=True)

    else:
        model_reference = resolve_model_reference(project_root, args.model)
        print("Pretrained model:", model_reference)

        model = YOLO(model_reference)

        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            workers=args.workers,
            project=str(project_dir),
            name=args.name,
            exist_ok=args.overwrite,
            pretrained=True,
            optimizer=args.optimizer,
            patience=args.patience,
            cache=args.cache,
            seed=args.seed,
            deterministic=True,
            amp=not args.no_amp,
            plots=True,
            val=True,
            save=True,
            save_period=args.save_period,
            single_cls=True,

            # Giữ mask chi tiết hơn mặc định.
            # mask_ratio=2 phù hợp hơn với lỗi nhỏ/mảnh như vết nứt,
            # nhưng sử dụng nhiều VRAM hơn mask_ratio=4.
            mask_ratio=args.mask_ratio,
            overlap_mask=True,

            # Augmentation nhẹ, tránh làm biến dạng vùng lỗi quá mức.
            degrees=3.0,
            translate=0.05,
            scale=0.25,
            fliplr=0.5,
            flipud=0.5,
            mosaic=args.mosaic,
            mixup=0.0,
            copy_paste=0.0,
            close_mosaic=10,
            cos_lr=True,
            verbose=True,
        )

    trainer = getattr(model, "trainer", None)
    save_dir_value = getattr(trainer, "save_dir", None)

    if save_dir_value is None:
        raise RuntimeError(
            "Không xác định được thư mục kết quả train từ Ultralytics."
        )

    save_dir = Path(save_dir_value).resolve()
    copied_weights = copy_weights(save_dir, export_dir)

    best_path = Path(copied_weights["best_destination"])

    print("\nValidation model tốt nhất:", best_path)
    best_model = YOLO(str(best_path))

    metrics = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        plots=True,
        verbose=True,
    )

    metrics_dict = safe_json_value(
        getattr(metrics, "results_dict", {})
    )

    summary_path = export_dir / "training_summary.json"
    summary_data = {
        "task": f"{args.product}_defect_segmentation",
        "class_mode": "single_class",
        "class_name": f"{args.product}_defect",
        "project_root": str(project_root),
        "data_yaml": str(data_yaml),
        "run_directory": str(save_dir),
        "exported_best_model": str(best_path),
        "device": str(device),
        "training_arguments": {
            "model": args.model,
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "patience": args.patience,
            "optimizer": args.optimizer,
            "mask_ratio": args.mask_ratio,
            "mosaic": args.mosaic,
            "seed": args.seed,
        },
        "dataset": dataset_summary,
        "validation_metrics": metrics_dict,
    }

    summary_path.write_text(
        json.dumps(summary_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("TRAIN SEGMENTATION HOÀN TẤT")
    print("=" * 65)
    print("Run directory:", save_dir)
    print("Model dùng cho web:", best_path)
    print("Training summary:", summary_path)
    print("=" * 65)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train YOLOv8-Seg một lớp tile_defect "
            "từ dataset MVTec AD Tile đã convert."
        )
    )

    parser.add_argument(
        "--product",
        default="tile",
        choices=["cable", "capsule", "metal_nut", "screw", "tile"],
        help="Tên dòng sản phẩm dùng trong báo cáo huấn luyện.",
    )

    parser.add_argument(
        "--root",
        default=None,
        help="Thư mục gốc dự án. Mặc định tự tìm.",
    )
    parser.add_argument(
        "--data",
        default="models/tile/seg_dataset/data.yaml",
        help="Đường dẫn data.yaml của segmentation dataset.",
    )
    parser.add_argument(
        "--model",
        default="yolov8n-seg.pt",
        help=(
            "Pretrained segmentation model. "
            "Có thể đổi thành yolov8s-seg.pt để tăng độ chính xác."
        ),
    )
    parser.add_argument(
        "--project",
        default="models/tile/seg_train_logs",
        help="Thư mục lưu toàn bộ kết quả từng lần train.",
    )
    parser.add_argument(
        "--name",
        default="train_real_mask",
        help="Tên lần train.",
    )
    parser.add_argument(
        "--export-dir",
        default="models/tile/seg_weights",
        help="Thư mục copy best.pt để ứng dụng web sử dụng.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=150,
        help="Số epoch train.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Kích thước ảnh train. Có thể dùng 960 cho lỗi nhỏ.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Batch size. Giảm xuống 2 nếu thiếu VRAM/RAM.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Windows nên để 0 để tránh lỗi multiprocessing.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, 0, 1, cpu hoặc mps.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Early stopping patience.",
    )
    parser.add_argument(
        "--optimizer",
        default="auto",
        choices=[
            "auto",
            "SGD",
            "Adam",
            "Adamax",
            "AdamW",
            "NAdam",
            "RAdam",
            "RMSProp",
        ],
        help="Optimizer.",
    )
    parser.add_argument(
        "--mask-ratio",
        type=int,
        default=2,
        help="Độ giảm mẫu mask. 2 chi tiết hơn 4 nhưng dùng nhiều VRAM hơn.",
    )
    parser.add_argument(
        "--mosaic",
        type=float,
        default=0.2,
        help="Mức Mosaic augmentation nhẹ.",
    )
    parser.add_argument(
        "--save-period",
        type=int,
        default=10,
        help="Lưu checkpoint sau mỗi N epoch.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Cache ảnh vào RAM. Không dùng nếu máy ít RAM.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Tắt mixed precision nếu GPU gặp lỗi AMP.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Cho phép ghi vào run cùng tên.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Đường dẫn last.pt để tiếp tục lần train bị gián đoạn.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        train(args)
    except KeyboardInterrupt:
        print("\nĐã dừng train theo yêu cầu người dùng.")
        sys.exit(130)
    except Exception as error:
        print("\nTRAIN SEGMENTATION THẤT BẠI")
        print(type(error).__name__ + ":", error)
        sys.exit(1)


if __name__ == "__main__":
    # Bắt buộc trên Windows để tránh lỗi multiprocessing.
    main()
