import os
from ..utils.config import MODELS_DIR

def detection_model_path(name='yolov8n.pt'):
    return os.path.join(MODELS_DIR, 'detection', name)
