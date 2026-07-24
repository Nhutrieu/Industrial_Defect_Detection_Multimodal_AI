"""Training script for YOLOv8 detection (phase 1: metal_nut).

Requirements enforced for PHASE 1:
 - model: yolov8n
 - epochs=10, batch=4, imgsz=416, device=0
 - save best model to models/detection/best.pt
"""
import os
import shutil
from pathlib import Path


def check_gpu():
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            name = torch.cuda.get_device_name(0)
            return True, name
        return False, None
    except Exception:
        return False, None


def prepare_yolo_dataset(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print('Prepare dataset at', out_dir)


def train(data_yaml='models/metal_nut/dataset/data.yaml', epochs=10, batch=4, imgsz=416, device=0):
    try:
        from ultralytics import YOLO
    except Exception:
        print('ultralytics not available; cannot run training')
        return

    has_gpu, gpu_name = check_gpu()
    if not has_gpu:
        print('WARNING: No CUDA GPU detected. Training will run on CPU which is slow.')
        device_str = 'cpu'
    else:
        print(f'Using GPU: {gpu_name}')
        device_str = str(device)

    model = YOLO('yolov8n.pt')

    base = Path('models') / 'metal_nut'
    dataset_dir = base / 'dataset'
    weights_dir = base / 'weights'
    logs_dir = base / 'logs'
    results_dir = base / 'results'
    for d in [dataset_dir, weights_dir, logs_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # train run will be stored under project_dir / run_name
    project_dir = base
    run_name = 'training'

    # enforce GPU device 0 (CUDA)
    if has_gpu:
        device_str = '0'
    else:
        device_str = 'cpu'

    model.train(data=data_yaml, epochs=epochs, imgsz=imgsz, batch=batch, device=device_str, project=str(project_dir), name=run_name)

    run_dir = project_dir / run_name
    # copy weights
    src_weights = run_dir / 'weights'
    if src_weights.exists():
        for name in ['best.pt', 'last.pt']:
            src = src_weights / name
            if src.exists():
                dst = weights_dir / name
                dst.write_bytes(src.read_bytes())
    else:
        print('Warning: no weights folder found in', run_dir)

    # copy logs (whole run folder)
    if run_dir.exists():
        dst_logs_run = logs_dir / run_name
        if dst_logs_run.exists():
            shutil.rmtree(dst_logs_run)
        shutil.copytree(run_dir, dst_logs_run)
        # also copy to results for predictions/plots
        dst_results_run = results_dir / run_name
        if dst_results_run.exists():
            shutil.rmtree(dst_results_run)
        shutil.copytree(run_dir, dst_results_run)

    # Final summary
    print('Dataset:')
    print(str(dataset_dir.resolve()))
    bestp = weights_dir / 'best.pt'
    print('Weights:')
    print(str(bestp.resolve() if bestp.exists() else bestp))
    print('Logs:')
    print(str(logs_dir.resolve()))
    print('Results:')
    print(str(results_dir.resolve()))


if __name__ == '__main__':
    train()
