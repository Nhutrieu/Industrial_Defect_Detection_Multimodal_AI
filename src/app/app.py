from flask import Flask, render_template, request, jsonify
import os
import time
import cv2
import json
import requests
import numpy as np
import unicodedata
from werkzeug.utils import secure_filename
from pathlib import Path
# =====================================================
# GEMINI CONFIG
# =====================================================

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
APP_DIR = Path(__file__).parent
UPLOAD_DIR = APP_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

STATIC_UPLOAD_DIR = APP_DIR / "static" / "uploads"
STATIC_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

from ..detection.predict_yolo import detect, save_detections
from ..multimodal.captioning import generate_caption
from ..segmentation.inference import predict_segmentation
from ..utils.visualization import build_segmentation_heatmap


app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(APP_DIR / "static")
)

# Lưu kết quả phân tích gần nhất để VQA chat hỏi tiếp theo context
LAST_ANALYSIS_CONTEXT = {}


# =====================================================
# MODEL CONFIG
# =====================================================

MODEL_PATHS = {
    "metal_nut": os.environ.get("METAL_NUT_WEIGHTS", "models/metal_nut/weights/best.pt"),
    "screw": os.environ.get("SCREW_WEIGHTS", "models/screw/weights/best.pt"),
    "tile": os.environ.get("TILE_WEIGHTS", "models/tile/weights/best.pt"),
    "capsule": os.environ.get("CAPSULE_WEIGHTS", "models/capsule/weights/best.pt"),
    "cable": os.environ.get("CABLE_WEIGHTS", "models/cable/weights/best.pt"),
}

CONF_THRESHOLDS = {
    "metal_nut": 0.15,
    "screw": 0.15,
    "tile": 0.15,
    "capsule": 0.15,
    "cable": 0.15,
}


def get_model_config(product_name):
    if product_name not in MODEL_PATHS:
        product_name = "metal_nut"

    weights = MODEL_PATHS[product_name]
    conf = CONF_THRESHOLDS.get(product_name, 0.5)
    return product_name, weights, conf


# =====================================================
# DETECTION / ANALYSIS HELPERS
# =====================================================

def get_main_defect_label(detections):
    if not detections:
        return "none"

    best_det = max(detections, key=lambda d: d.get("score", 0))
    return best_det.get("label", "defect")


def calc_bbox_area(detections, w, h):
    area = 0

    for d in detections:
        box = d.get("bbox")
        if not box:
            continue

        x1, y1, x2, y2 = [int(v) for v in box]

        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        area += max(0, x2 - x1) * max(0, y2 - y1)

    return area


def clip_bbox(bbox, image_width, image_height):
    if not bbox or len(bbox) != 4:
        return None

    x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(x1 + 1, min(x2, image_width))
    y2 = max(y1 + 1, min(y2, image_height))
    return x1, y1, x2, y2


def extract_roi_features(img, bbox, total_pixels, crop_output_path=None):
    clipped = clip_bbox(bbox, img.shape[1], img.shape[0])
    if clipped is None:
        return None

    x1, y1, x2, y2 = clipped
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    crop_image_url = None
    if crop_output_path:
        cv2.imwrite(str(crop_output_path), roi)
        crop_image_url = f"/static/uploads/{crop_output_path.name}"

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    area_pixels = int((x2 - x1) * (y2 - y1))
    mean_bgr = np.mean(roi.reshape(-1, 3), axis=0)
    std_bgr = np.std(roi.reshape(-1, 3), axis=0)

    return {
        "bbox": [x1, y1, x2, y2],
        "width": int(x2 - x1),
        "height": int(y2 - y1),
        "area_pixels": area_pixels,
        "area_percent": round((area_pixels / max(total_pixels, 1)) * 100, 2),
        "aspect_ratio": round((x2 - x1) / max((y2 - y1), 1), 3),
        "center": [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)],
        "mean_rgb": [round(float(mean_bgr[2]), 1), round(float(mean_bgr[1]), 1), round(float(mean_bgr[0]), 1)],
        "std_rgb": [round(float(std_bgr[2]), 1), round(float(std_bgr[1]), 1), round(float(std_bgr[0]), 1)],
        "edge_density": round(float(np.count_nonzero(edges) / max(edges.size, 1)), 4),
        "texture_variance": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "brightness_mean": round(float(np.mean(gray)), 2),
        "brightness_std": round(float(np.std(gray)), 2),
        "crop_image": crop_image_url,
    }


def extract_mask_features(mask_img, total_pixels):
    if mask_img is None or not np.count_nonzero(mask_img):
        return {
            "mask_pixels": 0,
            "mask_area_percent": 0.0,
            "largest_component_area": 0,
            "mask_bbox": [],
            "mask_centroid": [],
        }

    binary = (mask_img > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_pixels = int(np.count_nonzero(binary))

    largest_component_area = 0
    mask_bbox = []
    mask_centroid = []
    if contours:
        largest = max(contours, key=cv2.contourArea)
        largest_component_area = int(cv2.contourArea(largest))
        x, y, w, h = cv2.boundingRect(largest)
        mask_bbox = [int(x), int(y), int(x + w), int(y + h)]

        moments = cv2.moments(largest)
        if moments["m00"] != 0:
            mask_centroid = [
                round(float(moments["m10"] / moments["m00"]), 1),
                round(float(moments["m01"] / moments["m00"]), 1),
            ]

    return {
        "mask_pixels": mask_pixels,
        "mask_area_percent": round((mask_pixels / max(total_pixels, 1)) * 100, 2),
        "largest_component_area": largest_component_area,
        "mask_bbox": mask_bbox,
        "mask_centroid": mask_centroid,
    }


def save_heatmap_feature_image(img, heat_probability, output_prefix):
    """Lưu vùng ảnh gốc tương ứng với vùng nóng heatmap/probability, không tô màu heatmap."""
    if heat_probability is None or not output_prefix:
        return None

    prob = np.asarray(heat_probability)
    if prob.ndim == 3:
        prob = cv2.cvtColor(prob, cv2.COLOR_BGR2GRAY)

    prob = prob.astype(np.float32)
    if prob.size == 0 or float(np.max(prob)) <= 0:
        return None

    if float(np.max(prob)) <= 1.0:
        prob = prob * 255.0

    prob = np.clip(prob, 0, 255).astype(np.uint8)
    threshold = max(35, int(float(np.max(prob)) * 0.45))
    hot_mask = (prob >= threshold).astype(np.uint8) * 255

    if not np.count_nonzero(hot_mask):
        return None

    kernel = np.ones((5, 5), np.uint8)
    hot_mask = cv2.morphologyEx(hot_mask, cv2.MORPH_CLOSE, kernel)
    hot_mask = cv2.dilate(hot_mask, kernel, iterations=1)

    alpha = hot_mask

    output_path = STATIC_UPLOAD_DIR / f"heat_feature_{output_prefix}.png"
    source = img
    if source.shape[:2] != alpha.shape[:2]:
        source = cv2.resize(source, (alpha.shape[1], alpha.shape[0]), interpolation=cv2.INTER_LINEAR)

    feature_bgra = cv2.cvtColor(source, cv2.COLOR_BGR2BGRA)
    feature_bgra[:, :, 3] = alpha
    cv2.imwrite(str(output_path), feature_bgra)
    return f"/static/uploads/{output_path.name}"


def extract_defect_features(img, detections, mask_img, defect_label, quality, output_prefix=None, heat_probability=None):
    h, w = img.shape[:2]
    total_pixels = h * w
    regions = []

    for index, detection in enumerate(detections or [], start=1):
        roi_features = extract_roi_features(
            img,
            detection.get("bbox"),
            total_pixels,
        )
        if not roi_features:
            continue

        regions.append({
            "index": index,
            "label": detection.get("label", "defect"),
            "score": round(float(detection.get("score", 0)), 4),
            "position": detection.get("position", describe_bbox_position(detection.get("bbox"), w, h)),
            **roi_features,
        })

    mask_features = extract_mask_features(mask_img, total_pixels)
    heatmap_region_image = save_heatmap_feature_image(img, heat_probability, output_prefix)
    largest_region = max(regions, key=lambda item: item["area_pixels"], default=None)

    if quality == "PASS":
        summary = "Không phát hiện vùng lỗi nên không có đặc trưng lỗi cục bộ để trích xuất."
    elif largest_region:
        summary = (
            f"Trích xuất {len(regions)} vùng lỗi {defect_label}. "
            f"Vùng lớn nhất nằm ở {largest_region['position']}, "
            f"diện tích bbox {largest_region['area_percent']}% ảnh, "
            f"texture variance {largest_region['texture_variance']}."
        )
    else:
        summary = (
            f"Phát hiện {defect_label}, nhưng không tách được ROI bbox hợp lệ. "
            f"Mask lỗi chiếm {mask_features['mask_area_percent']}% ảnh."
        )

    return {
        "summary": summary,
        "heatmap_region_image": heatmap_region_image,
        "overall": {
            "image_width": w,
            "image_height": h,
            "total_pixels": total_pixels,
            "quality": quality,
            "defect_label": defect_label,
            **mask_features,
        },
        "regions": regions,
    }


def get_severity(quality, defect_count, defect_area_percent):
    if quality == "PASS":
        return "LOW"

    if defect_area_percent > 15.0 or defect_count > 4:
        return "CRITICAL"

    if defect_area_percent > 5.0 or defect_count >= 2:
        return "HIGH"

    return "MEDIUM"


def get_causes_and_recommendation(product_name, defect_label, quality, severity):
    """
    Fallback rule-based reasoning.
    Dùng khi chưa có GEMINI_API_KEY hoặc AI gọi lỗi.
    """

    if quality == "PASS":
        return [], "Chấp nhận sản phẩm, cho phép chuyển sang công đoạn tiếp theo."

    label = (defect_label or "defect").lower()

    if "crack" in label:
        causes = [
            "Có khả năng nứt do va đập hoặc áp lực cơ học.",
            "Vật liệu có thể bị ứng suất trong quá trình sản xuất."
        ]
    elif "scratch" in label:
        causes = [
            "Bề mặt có thể bị trầy do ma sát hoặc vận chuyển.",
            "Có khả năng tiếp xúc với vật sắc hoặc sai lệch khi gia công."
        ]
    elif "oil" in label or "stain" in label:
        causes = [
            "Bề mặt có thể bị bám dầu, bẩn hoặc nhiễm tạp chất.",
            "Quy trình vệ sinh hoặc xử lý bề mặt chưa ổn định."
        ]
    elif "missing" in label:
        causes = [
            "Có khả năng thiếu chi tiết trong quá trình lắp ráp.",
            "Cần kiểm tra lại công đoạn cấp phôi hoặc lắp ráp tự động."
        ]
    elif "bent" in label:
        causes = [
            "Chi tiết có thể bị cong do lực tác động hoặc gá đặt sai.",
            "Cần kiểm tra lại cơ cấu kẹp, ép hoặc vận chuyển."
        ]
    elif "poke" in label or "hole" in label:
        causes = [
            "Có dấu hiệu thủng hoặc bị đâm xuyên bề mặt.",
            "Cần kiểm tra vật sắc, khuôn ép hoặc thao tác đóng gói."
        ]
    elif "color" in label or "gray" in label:
        causes = [
            "Màu sắc hoặc bề mặt không đồng nhất.",
            "Có thể do sai lệch vật liệu, nhiệt độ hoặc lớp phủ."
        ]
    elif "glue" in label:
        causes = [
            "Có khả năng dư keo hoặc vệt dính trên bề mặt.",
            "Cần kiểm tra công đoạn dán, phủ hoặc vệ sinh bề mặt."
        ]
    elif "rough" in label:
        causes = [
            "Bề mặt có dấu hiệu nhám hoặc không đều.",
            "Có thể do lỗi gia công, mài hoặc xử lý bề mặt."
        ]
    elif "swap" in label:
        causes = [
            "Có khả năng sai vị trí hoặc đảo dây trong quá trình lắp ráp.",
            "Cần kiểm tra lại sơ đồ đấu nối và máy lắp dây."
        ]
    else:
        causes = [
            "Có dấu hiệu bất thường trên sản phẩm.",
            "Cần kiểm tra lại quy trình sản xuất và mẫu chuẩn."
        ]

    if severity == "CRITICAL":
        recommendation = "Loại bỏ sản phẩm ngay và kiểm tra lại dây chuyền sản xuất."
    elif severity == "HIGH":
        recommendation = "Tạm giữ sản phẩm, chuyển nhân viên QC kiểm tra lại trước khi quyết định."
    elif severity == "MEDIUM":
        recommendation = "Đánh dấu sản phẩm để kiểm tra bổ sung và theo dõi lỗi lặp lại."
    else:
        recommendation = "Cho phép kiểm tra lại nhanh, chưa cần loại bỏ ngay."

    return causes, recommendation


def describe_bbox_position(bbox, image_width, image_height):
    """Convert a bounding-box center into a position that non-technical users understand."""
    if not bbox or len(bbox) != 4 or not image_width or not image_height:
        return "không xác định được vị trí"

    x1, y1, x2, y2 = [float(value) for value in bbox]
    center_x = ((x1 + x2) / 2) / float(image_width)
    center_y = ((y1 + y2) / 2) / float(image_height)

    horizontal = "left" if center_x < 0.4 else "right" if center_x > 0.6 else "center"
    vertical = "top" if center_y < 0.4 else "bottom" if center_y > 0.6 else "middle"

    positions = {
        ("top", "left"): "góc trên bên trái ảnh",
        ("top", "center"): "phía trên, gần chính giữa ảnh",
        ("top", "right"): "góc trên bên phải ảnh",
        ("middle", "left"): "bên trái ảnh",
        ("middle", "center"): "chính giữa ảnh",
        ("middle", "right"): "bên phải ảnh",
        ("bottom", "left"): "góc dưới bên trái ảnh",
        ("bottom", "center"): "phía dưới, gần chính giữa ảnh",
        ("bottom", "right"): "góc dưới bên phải ảnh",
    }
    return positions[(vertical, horizontal)]


def normalize_detections_for_prompt(detections):
    """
    Rút gọn detection để đưa vào prompt AI.
    Tránh gửi dữ liệu quá dài.
    """

    normalized = []

    for d in detections or []:
        normalized.append({
            "label": d.get("label", "defect"),
            "score": round(float(d.get("score", 0)), 4),
            "bbox": d.get("bbox", []),
            "position": d.get("position", "không xác định được vị trí")
        })

    return normalized


def build_reasoning_prompt(
    product_name,
    defect_label,
    quality,
    severity,
    defect_count,
    max_conf,
    defect_area_percent,
    detections
):
    """
    Prompt này giúp AI tự phân tích :
    YOLO phát hiện trước, AI đọc kết quả đó để suy luận.
    """

    detections_json = json.dumps(
        normalize_detections_for_prompt(detections),
        ensure_ascii=False
    )

    return f"""
Bạn là AI kiểm định chất lượng trong nhà máy sản xuất công nghiệp.

Dữ liệu đầu vào bên dưới là kết quả phát hiện tự động từ mô hình YOLO.
Không được bịa thêm lỗi ngoài dữ liệu YOLO.
Nếu không có lỗi, hãy kết luận PASS rõ ràng.

THÔNG TIN SẢN PHẨM:
- Dòng sản phẩm: {product_name}
- Kết quả kiểm định: {quality}
- Loại lỗi chính từ YOLO: {defect_label}
- Số vùng lỗi phát hiện: {defect_count}
- Độ tin cậy cao nhất: {round(max_conf * 100, 1)}%
- Tỷ lệ vùng ảnh hưởng: {defect_area_percent}%
- Mức độ nghiêm trọng hệ thống: {severity}

DANH SÁCH DETECTION:
{detections_json}

Hãy trả về DUY NHẤT một JSON tiếng Việt hợp lệ theo cấu trúc:
{{
  "summary": "Tóm tắt ngắn gọn kết quả kiểm định.",
  "causes": ["Nguyên nhân khả dĩ 1", "Nguyên nhân khả dĩ 2"],
  "recommendation": "Khuyến nghị xử lý dây chuyền.",
  "decision_reason": "Giải thích vì sao PASS hoặc FAIL.",
  "inspection_note": "Ghi chú kỹ thuật ngắn cho nhân viên QC."
}}

Không dùng markdown.
Không bọc ```json.
Không thêm văn bản ngoài JSON.
"""
def call_gemini_reasoning(prompt):
    api_key = GEMINI_API_KEY

    if not api_key:
        print("GEMINI_API_KEY is not configured. Use fallback reasoning.")
        return None

    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/gemini-2.5-flash:generateContent?key={api_key}"
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 900,
            "responseMimeType": "application/json"
        }
    }

    try:
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()

        data = response.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]

        print("RAW GEMINI REASONING:", text)

        text = text.replace("```json", "").replace("```", "").strip()

        start = text.find("{")
        end = text.rfind("}") + 1

        if start == -1 or end == 0:
            print("Gemini did not return JSON")
            return None

        clean_json = text[start:end]

        try:
            return json.loads(clean_json)

        except Exception as e:
            print("JSON PARSE ERROR:", e)
            print(clean_json)

            return {
                "summary": text,
                "causes": [
                    "AI đã phân tích được kết quả YOLO nhưng phản hồi JSON chưa đúng định dạng.",
                    "Cần kiểm tra lại định dạng phản hồi từ Gemini."
                ],
                "recommendation": "Tạm giữ sản phẩm để QC kiểm tra lại theo kết quả phát hiện từ YOLO.",
                "decision_reason": "Gemini có phản hồi nhưng backend không parse được JSON hoàn chỉnh.",
                "inspection_note": "Lỗi parse JSON, không phải lỗi frontend."
            }

    except Exception as e:
        print("Gemini reasoning error:", e)

        if 'response' in locals():
            print("Gemini status:", response.status_code)
            print("Gemini response:", response.text)

        return None

def build_ai_reasoning(
    product_name,
    defect_label,
    quality,
    severity,
    defect_count,
    max_conf,
    defect_area_percent,
    detections,
    img
):
    """
    Hàm chính để sinh phân tích tự động.

    Ưu tiên:
    1. Gọi Gemini để phân tích tự động.
    2. Nếu lỗi hoặc chưa có API key thì dùng rule fallback.
    """

    prompt = build_reasoning_prompt(
        product_name=product_name,
        defect_label=defect_label,
        quality=quality,
        severity=severity,
        defect_count=defect_count,
        max_conf=max_conf,
        defect_area_percent=defect_area_percent,
        detections=detections
    )

    ai_result = call_gemini_reasoning(prompt)
    print("AI RESULT =", ai_result)

    if ai_result:
        return {
            "summary": ai_result.get("summary", "AI đã hoàn tất phân tích kiểm định."),
            "causes": ai_result.get("causes", []),
            "recommendation": ai_result.get("recommendation", "Chuyển QC kiểm tra lại."),
            "decision_reason": ai_result.get("decision_reason", ""),
            "inspection_note": ai_result.get("inspection_note", ""),
            "source": "gemini"
        }

    # Fallback nếu Gemini không hoạt động
    causes, recommendation = get_causes_and_recommendation(
        product_name,
        defect_label,
        quality,
        severity
    )

    fallback_caption = generate_caption(img, detections, None)

    return {
        "summary": fallback_caption,
        "causes": causes,
        "recommendation": recommendation,
        "decision_reason": (
            "Kết quả được xác định dựa trên số lượng vùng lỗi, độ tin cậy và tỷ lệ vùng ảnh hưởng."
        ),
        "inspection_note": "Đây là phân tích fallback theo rule vì AI reasoning chưa được cấu hình hoặc gọi lỗi.",
        "source": "fallback_rule"
    }


def build_chat_prompt(question, history_messages, context):
    history_lines = []
    for message in (history_messages or [])[-10:]:
        role = "Người dùng" if message.get("role") == "user" else "Trợ lý"
        content = str(message.get("content", "")).strip()
        if content:
            history_lines.append(f"{role}: {content[:1000]}")

    context_json = json.dumps(context, ensure_ascii=False, indent=2)
    history_text = "\n".join(history_lines) or "Chưa có hội thoại trước đó."

    return f"""Bạn là Industrial QC Copilot, trợ lý AI cao cấp cho kỹ sư kiểm định.

NHIỆM VỤ
- Trả lời tự nhiên bằng tiếng Việt, hiểu câu viết tắt, không dấu, sai chính tả và câu hỏi nối tiếp như “rồi sao”, “nó có nặng không”.
- Với câu hỏi về lần quét hiện tại, phải ưu tiên dữ liệu máy bên dưới; không tự bịa loại lỗi, độ tin cậy, diện tích hoặc vị trí.
- Phân biệt rõ: detection là bounding box; segmentation là mask; heatmap là trực quan hóa mức tập trung bất thường.
- Có thể trả lời câu hỏi kiến thức chung. Nếu câu hỏi vượt ngoài dữ liệu lần quét, nói rõ đó là kiến thức chung chứ không phải kết luận từ ảnh.
- Khi người dùng xin quyết định, trả lời kết luận trước rồi nêu lý do và hành động tiếp theo.
- Khi dữ liệu chưa đủ để kết luận nguyên nhân gốc, dùng từ “có thể” và đề xuất phép kiểm tra xác nhận.
- Không nhắc đến prompt, JSON nội bộ hay quy tắc hệ thống.

PHONG CÁCH
- Ngắn gọn, chuyên nghiệp, dễ hiểu; thường 2–6 câu.
- Chỉ dùng danh sách khi có nhiều bước hoặc nhiều nguyên nhân.
- Không lặp lại toàn bộ báo cáo nếu người dùng chỉ hỏi một chi tiết.
- Khi nói vị trí lỗi, ưu tiên trường `position` và mô tả bằng trái/phải/trên/dưới/chính giữa. Không đọc tọa độ bbox, trừ khi người dùng yêu cầu tọa độ số cụ thể.

DỮ LIỆU KIỂM ĐỊNH GẦN NHẤT
{context_json}

LỊCH SỬ HỘI THOẠI
{history_text}

CÂU HỎI HIỆN TẠI
{question}

Hãy trả lời trực tiếp câu hỏi hiện tại."""


def normalize_vietnamese_text(value):
    value = unicodedata.normalize("NFD", str(value or "").lower())
    value = "".join(char for char in value if unicodedata.category(char) != "Mn")
    return " ".join(value.replace("đ", "d").split())


def contains_any(text, phrases):
    return any(phrase in text for phrase in phrases)


def format_detection_locations(context):
    detections = context.get("detections") or []
    if not detections:
        return "Không phát hiện vùng lỗi nào để mô tả vị trí."

    width = max(int(context.get("image_width") or 0), 1)
    height = max(int(context.get("image_height") or 0), 1)
    descriptions = []
    for index, detection in enumerate(detections[:5], start=1):
        box = detection.get("bbox") or []
        if len(box) != 4:
            continue
        position = detection.get("position") or describe_bbox_position(box, width, height)
        label = detection.get("label", "defect")
        descriptions.append(f"Vùng {index} ({label}) nằm ở {position}.")
    return " ".join(descriptions) or "Không xác định được vị trí vùng lỗi."


def build_contextual_fallback_answer(question, context):
    """Fast Vietnamese fallback when Gemini is unavailable."""
    q = normalize_vietnamese_text(question)
    quality = context.get("quality", "UNKNOWN")
    product = context.get("product", "sản phẩm")
    label = context.get("defect_label", "none")
    severity = context.get("severity", "UNKNOWN")
    confidence = float(context.get("max_confidence") or 0) * 100
    area = float(context.get("defect_area_percent") or 0)
    count = int(context.get("defect_count") or 0)
    recommendation = context.get("recommendation") or "Chuyển QC kiểm tra lại sản phẩm."
    causes = context.get("causes") or []
    mask_source = context.get("mask_source", "unknown")

    if contains_any(q, ["xin chao", "chao ai", "hello", "hi "]) or q in {"hi", "hello", "chao"}:
        return f"Chào bạn. Mình đang có kết quả quét gần nhất của {product}: {quality}. Bạn có thể hỏi về lỗi, vị trí, mức độ, nguyên nhân hoặc cách xử lý."
    if contains_any(q, ["cam on", "thank", "thanks"]):
        return "Không có gì. Mình có thể tiếp tục giải thích kết quả hoặc đề xuất bước kiểm tra QC tiếp theo."
    if contains_any(q, ["bi gi", "loi gi", "phat hien gi", "ket qua", "tinh trang"]):
        if quality == "PASS":
            return f"Kết quả: {product} PASS, hệ thống chưa phát hiện vùng lỗi nào vượt ngưỡng."
        return f"Kết quả: {product} FAIL. Phát hiện {count} vùng {label}, độ tin cậy cao nhất {confidence:.1f}%, ảnh hưởng khoảng {area:.2f}% diện tích ảnh."
    if contains_any(q, ["o dau", "cho nao", "vi tri", "toa do", "nam dau"]):
        return format_detection_locations(context)
    if contains_any(q, ["nguyen nhan", "tai sao", "vi sao", "ly do", "sao bi"]):
        if quality == "PASS":
            return "Ảnh hiện tại chưa phát hiện lỗi nên chưa có cơ sở phân tích nguyên nhân lỗi."
        cause_text = "; ".join(causes) if causes else "chưa đủ dữ liệu để xác định nguyên nhân gốc"
        return f"Các nguyên nhân khả dĩ: {cause_text}. Đây là giả thuyết QC; cần kiểm tra máy, vật liệu và công đoạn tương ứng để xác nhận."
    if contains_any(q, ["nang khong", "nghiem trong", "muc do", "co nguy hiem"]):
        return f"Mức độ hiện tại: {severity}. Hệ thống dựa trên {count} vùng lỗi và tỷ lệ mask {area:.2f}%; độ tin cậy detection cao nhất là {confidence:.1f}%."
    if contains_any(q, ["lam gi", "xu ly", "sua sao", "khac phuc", "tiep theo", "roi sao", "nen lam"]):
        return f"Hành động đề xuất: {recommendation} Đồng thời lưu mẫu lỗi và kiểm tra công đoạn ngay trước vị trí phát hiện để tránh lỗi lặp lại."
    if contains_any(q, ["pass", "fail", "dat khong", "loai bo", "bo khong", "chap nhan"]):
        return f"Quyết định hiện tại là {quality}. {recommendation}"
    if contains_any(q, ["dien tich", "bao nhieu phan tram", "pixel", "rong bao nhieu"]):
        return f"Mask lỗi có {int(context.get('defect_pixels') or 0):,} pixel, tương đương khoảng {area:.2f}% diện tích ảnh."
    if contains_any(q, ["tin cay", "chac khong", "chinh xac", "confidence"]):
        return f"Độ tin cậy detection cao nhất là {confidence:.1f}%. Đây là độ tin cậy của mô hình, không phải xác suất tuyệt đối sản phẩm chắc chắn bị lỗi; trường hợp sát ngưỡng nên được QC xác nhận."
    if contains_any(q, ["mask", "phan vung", "segmentation"]):
        return f"Mask hiện được tạo từ nguồn `{mask_source}` và chiếm {area:.2f}% ảnh. YOLOv8-Seg là mask mô hình thật; `bbox_fallback` chỉ là vùng hộp thay thế khi chưa có model segmentation phù hợp."
    if contains_any(q, ["heatmap", "ban do nhiet", "mau do"]):
        return "Heatmap biểu diễn nơi tín hiệu bất thường tập trung: vùng nóng hơn là vùng model chú ý mạnh hơn. Nó hỗ trợ quan sát, còn quyết định PASS/FAIL vẫn dựa trên detection và mask."
    if contains_any(q, ["model", "mo hinh", "yolo", "ai nao"]):
        return f"Lần quét dùng model detection `{context.get('model_used', 'YOLO')}` và nguồn mask `{mask_source}`. Detection tìm vùng lỗi; segmentation xác định biên và diện tích chi tiết hơn."

    if quality == "PASS":
        return f"Theo lần quét gần nhất, {product} đang PASS và chưa có lỗi vượt ngưỡng. Với câu hỏi “{question}”, dữ liệu hiện tại chưa có thêm bằng chứng cụ thể; bạn có thể hỏi rõ về model, độ tin cậy hoặc quy trình QC."
    return (
        f"Theo lần quét gần nhất, {product} FAIL với {count} vùng {label}, mức {severity}, "
        f"diện tích ảnh hưởng {area:.2f}%. {recommendation}"
    )

def call_gemini_chat(prompt):
    """
    Chat hỏi đáp theo context gần nhất.
    Nếu chưa cấu hình Gemini, trả None để fallback sang answer_question cũ.
    """

    api_key = GEMINI_API_KEY

    if not api_key:
        return None

    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/gemini-2.5-flash:generateContent?key={api_key}"
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.45,
            "maxOutputTokens": 500
        }
    }

    try:
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()

        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    except Exception as e:
        print("Gemini chat error:", e)
        return None


# =====================================================
# IMAGE VISUALIZATION HELPERS
# =====================================================

# =====================================================
# ROUTES
# =====================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    global LAST_ANALYSIS_CONTEXT

    file = request.files.get("image")

    if not file:
        return jsonify({"error": "no file"}), 400

    fname = secure_filename(file.filename)
    path = UPLOAD_DIR / fname
    file.save(path)

    product_name = request.form.get("product", "metal_nut")
    product_name, weights, conf = get_model_config(product_name)

    img = cv2.imread(str(path))

    if img is None:
        return jsonify({"error": "cannot read image"}), 400

    h, w = img.shape[:2]
    total_pixels = h * w

    # 1. YOLO detect thật
    start_time = time.time()
    detections = detect(
        img,
        weights_path=weights,
        conf=conf
    )
    for detection in detections or []:
        detection["position"] = describe_bbox_position(
            detection.get("bbox"),
            w,
            h
        )
    inference_time = round((time.time() - start_time) * 1000, 1)

    # 2. Tính thông số thật từ detection
    defect_count = len(detections or [])
    max_conf = max(
        (d.get("score", 0) for d in detections),
        default=0
    )

    quality = "PASS" if defect_count == 0 else "FAIL"
    defect_label = get_main_defect_label(detections)

    segmentation = predict_segmentation(img, product_name, detections, quality)
    mask_img = segmentation.mask
    defect_pixels = int(np.count_nonzero(mask_img))
    defect_area_percent = round((defect_pixels / total_pixels) * 100, 2)
    defect_features = extract_defect_features(
        img=img,
        detections=detections,
        mask_img=mask_img,
        defect_label=defect_label,
        quality=quality,
        output_prefix=f"{product_name}_{Path(fname).stem}",
        heat_probability=segmentation.probability,
    )

    severity = get_severity(
        quality,
        defect_count,
        defect_area_percent
    )

    # 3. AI reasoning tự động giống Koi Doctor
    ai_reasoning = build_ai_reasoning(
        product_name=product_name,
        defect_label=defect_label,
        quality=quality,
        severity=severity,
        defect_count=defect_count,
        max_conf=max_conf,
        defect_area_percent=defect_area_percent,
        detections=detections,
        img=img
    )

    causes = ai_reasoning["causes"]
    recommendation = ai_reasoning["recommendation"]
    caption = ai_reasoning["summary"]

    # 4. Lưu ảnh output
    det_out = STATIC_UPLOAD_DIR / f"det_{product_name}_{fname}"
    heat_out = STATIC_UPLOAD_DIR / f"heat_{product_name}_{fname}"
    mask_out = STATIC_UPLOAD_DIR / f"mask_{product_name}_{fname}"
    orig_out = STATIC_UPLOAD_DIR / f"{product_name}_{fname}"

    save_detections(img, detections, str(det_out))

    heatmap_img = build_segmentation_heatmap(img, segmentation.probability)
    cv2.imwrite(str(heat_out), heatmap_img)
    cv2.imwrite(str(mask_out), mask_img)

    try:
        orig_out.write_bytes(path.read_bytes())
    except Exception:
        pass

    # 5. Context lưu lại cho VQA chat
    LAST_ANALYSIS_CONTEXT[fname] = {
        "filename": fname,
        "product": product_name,
        "defect_label": defect_label,
        "quality": quality,
        "severity": severity,
        "defect_count": defect_count,
        "max_confidence": float(max_conf),
        "defect_pixels": defect_pixels,
        "defect_area_percent": defect_area_percent,
        "image_width": w,
        "image_height": h,
        "model_used": weights,
        "mask_source": segmentation.source,
        "mask_is_fallback": segmentation.is_fallback,
        "detections": normalize_detections_for_prompt(detections),
        "causes": causes,
        "recommendation": recommendation,
        "caption": caption,
        "decision_reason": ai_reasoning.get("decision_reason", ""),
        "inspection_note": ai_reasoning.get("inspection_note", ""),
        "reasoning_source": ai_reasoning.get("source", "unknown"),
        "defect_features": defect_features
    }

    return jsonify({
        "filename": fname,
        "product": product_name,
        "defect_label": defect_label,
        "model_used": weights,
        "conf_threshold": conf,
        "defect_count": defect_count,
        "max_confidence": float(max_conf),
        "quality": quality,
        "severity": severity,
        "causes": causes,
        "recommendation": recommendation,
        "defect_pixels": defect_pixels,
        "defect_area_percent": defect_area_percent,
        "mask_source": segmentation.source,
        "mask_is_fallback": segmentation.is_fallback,
        "inference_time": inference_time,
        "caption": caption,
        "decision_reason": ai_reasoning.get("decision_reason", ""),
        "inspection_note": ai_reasoning.get("inspection_note", ""),
        "reasoning_source": ai_reasoning.get("source", "unknown"),
        "defect_features": defect_features,
        "detections": normalize_detections_for_prompt(detections),
        "defect_locations": [
            detection.get("position")
            for detection in detections or []
            if detection.get("position")
        ],
        "orig_image": f"/static/uploads/{orig_out.name}",
        "det_image": f"/static/uploads/{det_out.name}",
        "mask_image": f"/static/uploads/{mask_out.name}",
        "heat_image": f"/static/uploads/{heat_out.name}",
    })


@app.route("/vqa", methods=["POST"])
def vqa():
    data = request.json or {}

    fname = data.get("filename")
    question = data.get("question")
    history_messages = data.get("history", [])

    if not fname:
        return jsonify({"error": "missing filename"}), 400

    if not question and history_messages:
        question = history_messages[-1].get("content", "")

    if not question:
        return jsonify({"error": "missing question"}), 400

    path = UPLOAD_DIR / fname

    if not path.exists():
        return jsonify({"error": "file not found"}), 404

    img = cv2.imread(str(path))

    if img is None:
        return jsonify({"error": "cannot read image"}), 400

    context = LAST_ANALYSIS_CONTEXT.get(fname, {})

    if not context:
        return jsonify({
            "error": "missing inspection context",
            "answer": "Chưa có dữ liệu kiểm định cho ảnh này. Vui lòng quét lại ảnh trước khi đặt câu hỏi."
        }), 409

    # Ưu tiên Gemini chat theo context kết quả quét
    prompt = build_chat_prompt(
        question=question,
        history_messages=history_messages,
        context=context
    )

    gemini_answer = call_gemini_chat(prompt)

    if gemini_answer:
        return jsonify({
            "answer": gemini_answer,
            "source": "gemini_context_chat"
        })

    ans = build_contextual_fallback_answer(question, context)

    return jsonify({
        "answer": ans,
        "source": "contextual_rule_fallback"
    })


if __name__ == "__main__":
    STATIC_UPLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
