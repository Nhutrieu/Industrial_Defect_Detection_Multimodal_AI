# Industrial_Defect_Detection_Multimodal_AI

## 1. Tổng quan dự án

### Tên đề tài

Ứng dụng AI đa phương thức trong phát hiện, phân vùng và trả lời câu hỏi về lỗi sản phẩm công nghiệp.

### Mục tiêu chính

Xây dựng hệ thống AI theo pipeline multimodal sau:

```text
Image → Detection module (YOLOv8 / Faster R-CNN) → Bounding box
Image → Segmentation module (U-Net / SegFormer) → Mask
Image → CNN / ViT → Visual embedding
Text → Transformer → Text embedding
Visual embedding + Text embedding → Fusion module → Caption / Answer
```

### Ý nghĩa của đồ án

Đồ án này không chỉ dừng ở phát hiện lỗi, mà còn kết hợp:

- phát hiện defect bằng detector,
- phân vùng defect bằng segmentation,
- trích xuất đặc trưng ảnh bằng CNN/ViT,
- xử lý câu hỏi bằng Transformer,
- dùng fusion module để tạo caption hoặc câu trả lời cho người dùng.

---

## 2. Pipeline đề xuất cho đồ án

### 2.1 Detection branch

- Sử dụng YOLOv8 hoặc Faster R-CNN.
- Đầu ra: bounding box và nhãn lỗi.

### 2.2 Segmentation branch

- Sử dụng U-Net hoặc SegFormer.
- Đầu ra: mask vùng lỗi.

### 2.3 Visual encoder

- Dùng CNN hoặc ViT để trích xuất visual embedding từ ảnh sản phẩm.

### 2.4 Text encoder

- Dùng Transformer để trích xuất text embedding từ câu hỏi hoặc prompt.

### 2.5 Fusion module

- Kết hợp visual embedding và text embedding.
- Đầu ra: caption mô tả lỗi hoặc câu trả lời cho câu hỏi VQA.

---

## 3. Mục tiêu cụ thể

- Phát hiện lỗi sản phẩm công nghiệp.
- Phân vùng lỗi bằng mask.
- Sinh mô tả lỗi bằng caption.
- Trả lời câu hỏi về lỗi sản phẩm bằng VQA.
- Demo trên web để người dùng upload ảnh và hỏi câu hỏi.

---

## 4. Dataset đề xuất

- MVTec AD
- DAGM
- NEU Surface Defect Database

---

## 5. Cấu trúc module chính

- Detection module: YOLOv8 / Faster R-CNN
- Segmentation module: U-Net / SegFormer
- Visual encoder: CNN / ViT
- Text encoder: Transformer
- Fusion module: multimodal fusion
- Captioning / VQA module: sinh caption và trả lời câu hỏi

---

## 6. Điểm cần lưu ý khi viết báo cáo

Khi viết báo cáo hoặc slide, cần nhấn mạnh rằng đồ án đi theo hướng multimodal AI, không phải chỉ là vision-only detection. Pipeline phải được trình bày rõ như sau:

## 7. Những thiếu sót hiện tại và cách sửa

### 7.1 Thiếu sót hiện nay

- Mô-đun detection và segmentation đã có, nhưng chưa được trình bày rõ thành một pipeline liên kết.
- Mô-đun fusion có sẵn nhưng chưa được đưa vào luồng caption/VQA thực tế.
- Phần báo cáo còn dễ bị hiểu là đồ án chỉ làm phát hiện lỗi bằng YOLO, chưa nhấn mạnh nhánh ảnh + nhánh văn bản + fusion.
- Ứng dụng web hiện có caption và VQA, nhưng chưa cho thấy rõ rằng câu trả lời được tạo từ visual embedding + text embedding.

### 7.2 Cách sửa cho đúng pipeline

- Thêm một phần “Methodology” mô tả rõ 5 bước: detection, segmentation, visual encoder, text encoder, fusion.
- Trong code, dùng fusion module để kết nối visual embedding và text embedding trước khi sinh caption hoặc trả lời câu hỏi.
- Trong slide/báo cáo, vẽ sơ đồ pipeline theo đúng mẫu:

```text
Image → Detection / Segmentation → Visual features
Text question → Transformer → Text embedding
Visual + Text embedding → Fusion → Caption / Answer
```

### 7.3 Kết quả mong đợi

Sau khi sửa, đồ án sẽ không còn bị hiểu là “chỉ dùng YOLO để phát hiện lỗi”, mà sẽ được nhìn là một hệ thống multimodal AI hoàn chỉnh cho industrial defect inspection.

```text
Ảnh → detector/segmenter → feature map/mask
Câu hỏi → text encoder → text embedding
Visual embedding + Text embedding → Fusion → Caption/Answer
```

Nếu cần, có thể dùng sơ đồ Mermaid để trình bày rõ hơn cho giáo viên.
* Defect Label
* Severity
* Recommendation
* Causes

---

# 9. Heatmap

## Cách hoạt động

YOLO Detection

↓

Bounding Box

↓

Tạo vùng đỏ

↓

Gaussian Blur

↓

Overlay lên ảnh gốc

## Ý nghĩa

Vùng đỏ = khu vực nghi ngờ lỗi.

---

# 10. Mask

## Hiện tại

Mask giả theo Bounding Box.

Không phải Segmentation Mask thật.

## Tương lai

Tile sẽ dùng Segmentation Mask thật.

---

# 11. Các lỗi đã gặp

## Build Mask

```text
NameError:
build_mask_and_overlay
```

Đã sửa:

* bỏ Overlay
* chỉ giữ Mask

---

## Heatmap quá lớn

Nguyên nhân:

Bounding Box phủ toàn vùng.

Đã sửa:

* giới hạn vùng lỗi
* blur hợp lý hơn

---

## Gemini JSON Error

```text
Unterminated string
```

Nguyên nhân:

Gemini trả JSON lỗi.

Đã sửa:

* clean json
* responseMimeType

---

## Gemini 429

```text
Too Many Requests
```

Nguyên nhân:

Quota Free Tier.

Đã sửa:

* fallback reasoning
* fallback VQA

---

# 12. Các lần nâng cấp code

## Version 1

Detection cơ bản.

## Version 2

Heatmap.

## Version 3

Mask.

## Version 4

AI Inspection Report.

## Version 5

Gemini Reasoning.

## Version 6

VQA Chat.

## Version 7

Natural Language Chat.

Ví dụ:

* sao bị vậy
* lý do bị
* có nặng không
* sửa sao

---

# 13. Chức năng đã bỏ

## Overlay

Lý do:

Giống Heatmap.

Không tạo thêm giá trị.

Đã loại bỏ.

---

# 14. Chức năng chưa làm

## Inspection History

Lưu lịch sử kiểm định.

## Root Cause Analysis

AI đánh giá xác suất nguyên nhân.

Ví dụ:

* Nhiệt độ gia công: 70%
* Va đập vận chuyển: 20%
* Sai lệch vật liệu: 10%

---

# 15. Roadmap tiếp theo

## Ưu tiên 1

Ổn định Gemini Reasoning.

## Ưu tiên 2

VQA hiểu câu hỏi tự nhiên hơn.

## Ưu tiên 3

Root Cause Analysis.

## Ưu tiên 4

Dashboard đẹp và cân đối hơn.

## Ưu tiên 5

Segmentation thật cho nhiều lớp hơn.

---

# 16. Kết luận

Đồ án hiện tại đã đáp ứng:

* Defect Detection
* Defect Segmentation
* Quality Inspection
* AI Reasoning
* Multi-modal AI
* VQA (Reasoning)

Định hướng cuối:

Industrial Quality Inspection + Multi-modal AI + VQA Reasoning.
