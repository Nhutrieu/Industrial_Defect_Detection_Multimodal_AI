# Industrial Defect Detection Multimodal AI

## Quality Inspection + Visual Question Answering (VQA)

---

# 1. INPUT

Hệ thống nhận dữ liệu đầu vào từ người dùng và môi trường sản xuất.

## 1.1 Product Image

Ảnh sản phẩm cần kiểm tra chất lượng.

Định dạng hỗ trợ:

* JPG
* JPEG
* PNG

Ví dụ:

* Tile Surface
* Metal Nut
* Screw
* Capsule
* Cable

---

## 1.2 Product Category

Người dùng lựa chọn loại sản phẩm:

* Tile
* Metal Nut
* Screw
* Capsule
* Cable

Mỗi loại sản phẩm sử dụng mô hình YOLO riêng đã được huấn luyện.

---

## 1.3 User Question

Người dùng có thể đặt câu hỏi bằng ngôn ngữ tự nhiên.

Ví dụ:

* Lỗi gì được phát hiện?
* Nguyên nhân gây lỗi là gì?
* Mức độ nghiêm trọng như thế nào?
* Có nên loại bỏ sản phẩm không?
* Lỗi nằm ở đâu?
* Kỹ sư nên xử lý như thế nào?

---

## 1.4 AI Context

Dữ liệu được sinh ra từ quá trình kiểm tra:

* Detection Results
* Segmentation Results
* Heatmap Information
* Quality Score
* Severity
* Confidence Score

Các dữ liệu này sẽ được sử dụng cho quá trình suy luận AI.

---

# 2. USER'S REQUIREMENT

## 2.1 Bài toán thực tế

Trong môi trường sản xuất công nghiệp, việc kiểm tra chất lượng sản phẩm thường được thực hiện thủ công bởi nhân viên QC.

Nhược điểm:

* Tốn thời gian.
* Dễ xảy ra sai sót.
* Không phát hiện được các lỗi nhỏ.
* Khó phân tích nguyên nhân lỗi.
* Không hỗ trợ hỏi đáp tự động.

---

## 2.2 Yêu cầu người dùng

Hệ thống cần:

* Tự động phát hiện lỗi.
* Tự động phân vùng lỗi.
* Tính toán diện tích lỗi.
* Hiển thị trực quan vùng lỗi.
* Đánh giá PASS/FAIL.
* Sinh báo cáo tự động.
* Giải thích nguyên nhân lỗi.
* Hỗ trợ hỏi đáp bằng AI.
* Hiển thị Dashboard theo dõi chất lượng.

---

# 3. FEATURES

## Feature 1: Defect Detection

Mục tiêu:

Phát hiện lỗi trên bề mặt sản phẩm.

Kết quả:

* Bounding Box
* Defect Label
* Confidence Score

---

## Feature 2: Defect Segmentation

Mục tiêu:

Xác định chính xác vùng lỗi.

Kết quả:

* Defect Mask
* Defect Area
* Defect Ratio

---

## Feature 3: Heatmap Analysis

Mục tiêu:

Hiển thị khu vực bất thường.

Kết quả:

* Heatmap Image
* Defect Concentration

---

## Feature 4: Quality Inspection

Mục tiêu:

Đánh giá chất lượng sản phẩm.

Kết quả:

* PASS
* FAIL
* Severity
* Quality Score

---

## Feature 5: AI Captioning

Mục tiêu:

Tự động mô tả kết quả kiểm định.

Ví dụ:

"Phát hiện lỗi tile_defect trên bề mặt sản phẩm với độ tin cậy 87%, ảnh hưởng khoảng 3.17% diện tích."

---

## Feature 6: Root Cause Analysis

Mục tiêu:

Phân tích nguyên nhân có thể gây ra lỗi.

Ví dụ:

* Sai lệch máy móc.
* Lỗi nguyên liệu.
* Va đập vận chuyển.
* Sai sót quy trình sản xuất.

---

## Feature 7: Visual Question Answering (VQA)

Mục tiêu:

Cho phép người dùng hỏi đáp với hệ thống AI.

Ví dụ:

* Lỗi gì được phát hiện?
* Tại sao sản phẩm bị lỗi?
* Có nên loại bỏ sản phẩm không?
* Kỹ sư nên làm gì tiếp theo?

---

## Feature 8: Dashboard Monitoring

Mục tiêu:

Theo dõi chất lượng sản xuất.

Hiển thị:

* Total Scan
* PASS Count
* FAIL Count
* Defect Rate
* Most Common Defect
* Active Model

---

# 4. TECH SOLUTIONS

## 4.1 Detection Model

Công nghệ:

YOLOv8

Vai trò:

* Defect Detection
* Bounding Box Prediction

---

## 4.2 Segmentation Model

Công nghệ:

YOLOv8-Seg

Vai trò:

* Defect Segmentation
* Area Calculation

---

## 4.3 Visual Encoder

Công nghệ:

CLIP Vision Transformer (ViT)

Vai trò:

* Trích xuất đặc trưng hình ảnh.
* Tạo Visual Embedding.

---

## 4.4 Text Encoder

Công nghệ:

Sentence Transformer (MiniLM)

Vai trò:

* Trích xuất đặc trưng văn bản.
* Tạo Text Embedding.

---

## 4.5 Fusion Module

Vai trò:

Kết hợp:

* Visual Embedding
* Text Embedding
* Detection Results
* Segmentation Results

---

## 4.6 Large Language Model

Công nghệ:

* OpenAI GPT
  hoặc
* Google Gemini

Vai trò:

* Captioning
* Reasoning
* Root Cause Analysis
* VQA

---

## 4.7 Web Application

Backend:

* Python
* Flask

Frontend:

* HTML
* CSS
* JavaScript

---

# 5. LOGIC + AI

## Processing Pipeline

Input Image

↓

YOLOv8 Detection

↓

YOLOv8 Segmentation

↓

Heatmap Generation

↓

Feature Extraction

↓

CLIP Vision Encoder

↓

Visual Embedding

↓

Fusion Module

↑

Sentence Transformer

↑

User Question

↓

Text Embedding

↓

Multimodal Reasoning

↓

Caption Generation

↓

Root Cause Analysis

↓

Visual Question Answering

↓

Quality Inspection

↓

PASS / FAIL

---

## AI Reasoning Flow

Bước 1:

Phát hiện lỗi bằng YOLOv8.

Bước 2:

Phân vùng lỗi bằng YOLOv8-Seg.

Bước 3:

Tính toán diện tích lỗi.

Bước 4:

Sinh Heatmap.

Bước 5:

CLIP tạo Visual Embedding.

Bước 6:

MiniLM tạo Text Embedding.

Bước 7:

Fusion Module kết hợp thông tin.

Bước 8:

LLM thực hiện suy luận.

Bước 9:

Sinh Caption.

Bước 10:

Sinh Root Cause Analysis.

Bước 11:

Trả lời VQA.

Bước 12:

Đưa ra quyết định PASS hoặc FAIL.

---

# 6. IMPLEMENT

## Dataset

* NEU Surface Defect Dataset
* MVTec AD Dataset

---

## Detection Training

Mô hình:

YOLOv8

Output:

* best.pt

---

## Segmentation Training

Mô hình:

YOLOv8-Seg

Output:

* segmentation_model.pt

---

## Backend Modules

* Detection Module
* Segmentation Module
* Heatmap Module
* VQA Module
* AI Reasoning Module
* Dashboard Module

---

## Frontend Modules

* Upload Interface
* Result Viewer
* Dashboard
* AI Assistant

---

# 7. TEST

## Detection Testing

Đánh giá:

* Precision
* Recall
* mAP

---

## Segmentation Testing

Đánh giá:

* IoU
* Mask Accuracy

---

## Functional Testing

Kiểm tra:

* Upload Image
* Detection
* Segmentation
* Heatmap
* Quality Inspection
* AI Captioning
* VQA

---

## Performance Testing

Đánh giá:

* Response Time
* Inference Time
* Resource Usage

---

## User Acceptance Testing

Đánh giá:

* Accuracy
* Usability
* Reliability
* User Experience

---

# 8. OUTPUT

Sau khi xử lý, hệ thống trả về:

## Detection Result

* Defect Label
* Bounding Box
* Confidence Score

---

## Segmentation Result

* Defect Mask
* Defect Boundary
* Defect Area

---

## Heatmap Result

* Defect Concentration
* Anomaly Region

---

## Quality Inspection Result

* PASS / FAIL
* Severity
* Quality Score

---

## AI Analysis

* Caption
* Root Cause Analysis
* Corrective Actions
* Preventive Actions

---

## VQA Answer

Trả lời các câu hỏi của người dùng dựa trên dữ liệu thực tế.

---

## Dashboard Statistics

* Total Scan
* PASS Count
* FAIL Count
* Defect Rate
* Most Common Defect

---

# 9. SCOPE

## In Scope

* Defect Detection
* Defect Segmentation
* Heatmap Analysis
* Quality Inspection
* AI Captioning
* Root Cause Analysis
* VQA
* Dashboard Monitoring
* Multimodal AI Reasoning

---

## Out of Scope

Điều khiển robot tự động.
Tích hợp hệ thống MES và ERP.
Quản lý kho sản phẩm.
Lập kế hoạch sản xuất.
Triển khai dây chuyền sản xuất thời gian thực quy mô công nghiệp.

---

# Expected Benefits

* Giảm thời gian kiểm tra chất lượng.
* Tăng độ chính xác phát hiện lỗi.
* Hỗ trợ kỹ sư QC ra quyết định.
* Tự động hóa quy trình kiểm định.
* Hỗ trợ phân tích nguyên nhân lỗi.
* Nâng cao hiệu quả sản xuất công nghiệp.
