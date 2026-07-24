from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPORT_DIR = ROOT / "reports"
ASSET_DIR = REPORT_DIR / "_build" / "assets"
OUTPUT = REPORT_DIR / "Bao_cao_do_an_Industrial_Defect_Multimodal_AI.docx"

# Preset: narrative_proposal, exact Word-oriented tokens from design_presets.md.
PAGE_WIDTH_DXA = 12240
PAGE_HEIGHT_DXA = 15840
MARGIN_DXA = 1440
CONTENT_WIDTH_DXA = 9360
TABLE_INDENT_DXA = 120
FONT = "Calibri"
NAVY = "20384F"
BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
GOLD = "B38B2E"
TEXT = "202124"
MUTED = "667085"
WHITE = "FFFFFF"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for key, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{key}"))
        if node is None:
            node = OxmlElement(f"w:{key}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_table_geometry(table, widths):
    assert sum(widths) == CONTENT_WIDTH_DXA
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr

    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(CONTENT_WIDTH_DXA))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(TABLE_INDENT_DXA))
    tbl_ind.set(qn("w:type"), "dxa")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        for index, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(widths[index]))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_run_font(run, size=None, bold=None, italic=None, color=None, name=FONT):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:cs"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def style_paragraph_runs(paragraph, size=11, color=TEXT):
    for run in paragraph.runs:
        set_run_font(run, size=size, color=color)


def configure_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor.from_string(TEXT)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.333

    tokens = {
        "Heading 1": (16, BLUE, 18, 10),
        "Heading 2": (13, BLUE, 12, 6),
        "Heading 3": (12, DARK_BLUE, 8, 4),
    }
    for name, (size, color, before, after) in tokens.items():
        style = doc.styles[name]
        style.font.name = FONT
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = doc.styles[name]
        style.font.name = FONT
        style.font.size = Pt(11)
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.194)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.208

    caption = doc.styles["Caption"]
    caption.font.name = FONT
    caption.font.size = Pt(9.5)
    caption.font.italic = True
    caption.font.color.rgb = RGBColor.from_string(MUTED)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(10)


def add_page_field(paragraph):
    run = paragraph.add_run()
    fld_char = OxmlElement("w:fldChar")
    fld_char.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((fld_char, instr, separate, text, end))


def configure_page(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.right_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)
    section.different_first_page_header_footer = True

    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run("INDUSTRIAL DEFECT DETECTION MULTIMODAL AI")
    set_run_font(run, size=8.5, bold=True, color=MUTED)

    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.space_before = Pt(0)
    run = p.add_run("Trang ")
    set_run_font(run, size=9, color=MUTED)
    add_page_field(p)


def add_title_page(doc):
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("[TÊN TRƯỜNG / KHOA]")
    set_run_font(r, size=12, bold=True, color=NAVY)
    p.paragraph_format.space_after = Pt(4)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("BÁO CÁO ĐỒ ÁN")
    set_run_font(r, size=14, bold=True, color=GOLD)
    p.paragraph_format.space_after = Pt(32)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("XÂY DỰNG HỆ THỐNG AI ĐA PHƯƠNG THỨC\nPHÁT HIỆN VÀ PHÂN VÙNG LỖI\nSẢN PHẨM CÔNG NGHIỆP")
    set_run_font(r, size=23, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Industrial Defect Detection Multimodal AI")
    set_run_font(r, size=13, italic=True, color=MUTED)
    p.paragraph_format.space_after = Pt(44)

    table = doc.add_table(rows=4, cols=2)
    set_table_geometry(table, [2700, 6660])
    table.style = "Table Grid"
    rows = [
        ("Sinh viên thực hiện", "[HỌ VÀ TÊN]"),
        ("Mã số sinh viên", "[MSSV]"),
        ("Giảng viên hướng dẫn", "[HỌ TÊN GIẢNG VIÊN]"),
        ("Lớp / Khóa", "[LỚP / KHÓA]"),
    ]
    for row, (label, value) in zip(table.rows, rows):
        row.cells[0].text = label
        row.cells[1].text = value
        set_cell_shading(row.cells[0], LIGHT_BLUE)
        for run in row.cells[0].paragraphs[0].runs:
            set_run_font(run, size=10.5, bold=True, color=NAVY)
        for run in row.cells[1].paragraphs[0].runs:
            set_run_font(run, size=10.5, color=TEXT)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(44)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("TP. HỒ CHÍ MINH, 2026")
    set_run_font(r, size=11, bold=True, color=NAVY)
    doc.add_page_break()


def add_heading(doc, text, level=1):
    return doc.add_heading(text, level=level)


def add_body(doc, text, bold_lead=None):
    p = doc.add_paragraph()
    if bold_lead and text.startswith(bold_lead):
        r = p.add_run(bold_lead)
        set_run_font(r, bold=True, size=11)
        r = p.add_run(text[len(bold_lead):])
        set_run_font(r, size=11)
    else:
        r = p.add_run(text)
        set_run_font(r, size=11)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(item)
        set_run_font(r, size=11)


def add_numbers(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        r = p.add_run(item)
        set_run_font(r, size=11)


def add_callout(doc, label, text, fill=LIGHT_BLUE):
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [CONTENT_WIDTH_DXA])
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(f"{label}: ")
    set_run_font(r, size=10.5, bold=True, color=NAVY)
    r = p.add_run(text)
    set_run_font(r, size=10.5, color=TEXT)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_caption(doc, text):
    p = doc.add_paragraph(style="Caption")
    p.add_run(text)
    return p


def add_picture(doc, path, caption, width=6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    picture = p.add_run().add_picture(str(path), width=Inches(width))
    picture._inline.docPr.set("title", caption)
    picture._inline.docPr.set("descr", caption)
    add_caption(doc, caption)


def add_data_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_geometry(table, widths)
    set_repeat_table_header(table.rows[0])
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = str(header)
        set_cell_shading(cell, LIGHT_BLUE)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in cell.paragraphs[0].runs:
            set_run_font(run, size=9.5, bold=True, color=NAVY)
    for row_data in rows:
        row = table.add_row()
        for index, value in enumerate(row_data):
            cell = row.cells[index]
            cell.text = str(value)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if index == 0 else WD_ALIGN_PARAGRAPH.CENTER
            for run in cell.paragraphs[0].runs:
                set_run_font(run, size=9.5, color=TEXT)
    set_table_geometry(table, widths)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    return table


def add_toc_field(doc):
    p = doc.add_paragraph()
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-3" \\h \\z \\u'
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "Mục lục sẽ được cập nhật tự động khi mở bằng Microsoft Word."
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.extend((fld_begin, instr, fld_sep, placeholder, fld_end))


def generate_assets():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.axis("off")
    boxes = [
        (0.02, "Ảnh sản phẩm", "Image input"),
        (0.21, "YOLO Detection", "BBox + confidence"),
        (0.40, "YOLOv8-Seg", "Mask + area"),
        (0.59, "Heatmap", "Anomaly focus"),
        (0.78, "AI Reasoning", "Report + VQA"),
    ]
    for x, title, subtitle in boxes:
        rect = plt.Rectangle((x, 0.38), 0.16, 0.28, facecolor="#E8EEF5", edgecolor="#2E74B5", linewidth=2)
        ax.add_patch(rect)
        ax.text(x + 0.08, 0.55, title, ha="center", va="center", fontsize=11, fontweight="bold", color="#20384F")
        ax.text(x + 0.08, 0.45, subtitle, ha="center", va="center", fontsize=9, color="#667085")
    for x in (0.18, 0.37, 0.56, 0.75):
        ax.annotate("", xy=(x + 0.025, 0.52), xytext=(x, 0.52), arrowprops=dict(arrowstyle="->", color="#B38B2E", lw=2.2))
    ax.text(0.5, 0.82, "PIPELINE KIỂM ĐỊNH ĐA PHƯƠNG THỨC", ha="center", fontsize=14, fontweight="bold", color="#20384F")
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "pipeline.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    products = ["Cable", "Capsule", "Metal Nut", "Screw"]
    p = [0.689, 0.644, 0.919, 0.955]
    r = [0.613, 0.552, 0.873, 0.444]
    m50 = [0.641, 0.547, 0.915, 0.591]
    m95 = [0.340, 0.209, 0.648, 0.265]
    x = np.arange(len(products))
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    width = 0.19
    ax.bar(x - 1.5 * width, p, width, label="Precision", color="#2E74B5")
    ax.bar(x - 0.5 * width, r, width, label="Recall", color="#5B9BD5")
    ax.bar(x + 0.5 * width, m50, width, label="Mask mAP50", color="#70AD47")
    ax.bar(x + 1.5 * width, m95, width, label="Mask mAP50-95", color="#B38B2E")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Giá trị")
    ax.set_xticks(x, products)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=2, frameon=False)
    ax.set_title("Kết quả validation YOLOv8-Seg theo sản phẩm", color="#20384F", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "segmentation_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    for product, color in zip(("cable", "capsule", "metal_nut", "screw"), ("#2E74B5", "#70AD47", "#B38B2E", "#A64D79")):
        csv_path = ROOT / "models" / product / "seg_train_logs" / "train_real_mask" / "results.csv"
        data = np.genfromtxt(csv_path, delimiter=",", names=True)
        metric_name = next(name for name in data.dtype.names if "mAP50M" in name)
        ax.plot(np.arange(1, len(data) + 1), data[metric_name], label=product, linewidth=2, color=color)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mask mAP50")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    ax.set_title("Diễn biến Mask mAP50 trong quá trình huấn luyện", color="#20384F", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    from src.detection.predict_yolo import detect, save_detections
    from src.segmentation.inference import predict_segmentation
    from src.utils.visualization import build_segmentation_heatmap

    sample_path = ROOT / "models/metal_nut/seg_dataset/images/val/flip_005.png"
    image = cv2.imread(str(sample_path))
    detections = detect(image, "models/metal_nut/weights/best.pt", conf=0.5)
    segmentation = predict_segmentation(image, "metal_nut", detections, "FAIL")
    detected_path = ASSET_DIR / "sample_detected.png"
    save_detections(image, detections, detected_path)
    heatmap = build_segmentation_heatmap(image, segmentation.probability)

    panels = [
        (image, "Ảnh gốc"),
        (cv2.imread(str(detected_path)), "Detection"),
        (segmentation.mask, "Segmentation mask"),
        (heatmap, "Heatmap"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, (panel, title) in zip(axes.ravel(), panels):
        if panel.ndim == 2:
            ax.imshow(panel, cmap="gray")
        else:
            ax.imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontweight="bold", color="#20384F")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "metal_nut_demo.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_document():
    doc = Document()
    configure_styles(doc)
    configure_page(doc)

    settings = doc.settings._element
    update_fields = settings.find(qn("w:updateFields"))
    if update_fields is None:
        update_fields = OxmlElement("w:updateFields")
        settings.append(update_fields)
    update_fields.set(qn("w:val"), "true")

    add_title_page(doc)

    add_heading(doc, "LỜI CAM ĐOAN", 1)
    add_body(doc, "Tôi cam đoan nội dung báo cáo phản ánh quá trình xây dựng, thử nghiệm và đánh giá hệ thống trong phạm vi đồ án. Các số liệu thực nghiệm được lấy từ checkpoint, log huấn luyện và mã nguồn của dự án. Những tài liệu tham khảo được ghi rõ ở cuối báo cáo. Các trường thông tin cá nhân trên trang bìa cần được sinh viên cập nhật trước khi nộp.")
    add_heading(doc, "LỜI CẢM ƠN", 1)
    add_body(doc, "Em xin chân thành cảm ơn giảng viên hướng dẫn đã hỗ trợ định hướng đề tài, góp ý phương pháp và theo dõi quá trình thực hiện. Em cũng cảm ơn nhà trường, khoa chuyên môn và các tác giả của MVTec AD, Ultralytics cùng cộng đồng mã nguồn mở đã cung cấp dữ liệu và công cụ phục vụ nghiên cứu.")
    doc.add_page_break()

    add_heading(doc, "TÓM TẮT", 1)
    add_body(doc, "Đồ án xây dựng một hệ thống kiểm định chất lượng sản phẩm công nghiệp dựa trên trí tuệ nhân tạo đa phương thức. Hệ thống tiếp nhận ảnh sản phẩm, sử dụng mô hình YOLO để phát hiện vùng bất thường, YOLOv8-Seg để tạo mask phân vùng, sau đó sinh heatmap, tính diện tích ảnh hưởng và đưa kết quả vào mô-đun suy luận để tạo báo cáo hoặc trả lời câu hỏi của người vận hành. Năm nhóm sản phẩm được khảo sát gồm cable, capsule, metal nut, screw và tile từ bộ dữ liệu MVTec AD. Bốn mô hình segmentation mới được huấn luyện theo từng sản phẩm; Metal Nut đạt kết quả tốt nhất với Mask mAP50 bằng 0,915 và Mask mAP50-95 bằng 0,648. Ứng dụng web Flask cho phép tải ảnh, quan sát ảnh gốc, detection, mask, heatmap, kết quả PASS/FAIL và hội thoại theo ngữ cảnh. Kết quả cho thấy giải pháp phù hợp cho mục đích minh họa và hỗ trợ QC, nhưng vẫn cần mở rộng đánh giá end-to-end, dữ liệu ngoài hiện trường và phân loại lỗi đa lớp trước khi triển khai sản xuất.")
    add_body(doc, "Từ khóa: industrial defect detection, YOLOv8-Seg, instance segmentation, heatmap, MVTec AD, multimodal AI, visual question answering.")
    add_heading(doc, "ABSTRACT", 1)
    add_body(doc, "This project presents a multimodal AI system for industrial product inspection. The pipeline combines YOLO-based defect detection, product-specific YOLOv8-Seg models for pixel-level localization, probability-derived heatmaps, quality scoring, automated reporting, and contextual question answering. Five MVTec AD product categories are supported: cable, capsule, metal nut, screw, and tile. Among the newly trained segmentation models, Metal Nut achieved the strongest validation result with a Mask mAP50 of 0.915 and a Mask mAP50-95 of 0.648. A Flask web application integrates the complete workflow and provides visual evidence together with PASS/FAIL decisions and operator-oriented explanations. The current system is suitable as a research prototype; further work should focus on multi-class defects, external test data, calibration, and production-grade monitoring.")
    doc.add_page_break()

    add_heading(doc, "MỤC LỤC", 1)
    add_toc_field(doc)
    add_heading(doc, "DANH MỤC TỪ VIẾT TẮT", 1)
    add_data_table(doc, ["Từ viết tắt", "Diễn giải"], [
        ("AI", "Artificial Intelligence - Trí tuệ nhân tạo"),
        ("CNN", "Convolutional Neural Network"),
        ("IoU", "Intersection over Union"),
        ("mAP", "Mean Average Precision"),
        ("QC", "Quality Control - Kiểm soát chất lượng"),
        ("VQA", "Visual Question Answering"),
        ("ViT", "Vision Transformer"),
    ], [2200, 7160])
    doc.add_page_break()

    add_heading(doc, "CHƯƠNG 1. TỔNG QUAN ĐỀ TÀI", 1)
    add_heading(doc, "1.1. Bối cảnh", 2)
    add_body(doc, "Kiểm tra ngoại quan là một khâu quan trọng trong sản xuất. Phương pháp thủ công phụ thuộc vào kinh nghiệm người kiểm tra, dễ bị ảnh hưởng bởi mệt mỏi và khó duy trì tính nhất quán khi sản lượng tăng. Thị giác máy tính cho phép tự động hóa việc phát hiện vùng bất thường; tuy nhiên, một hệ thống chỉ trả về bounding box chưa cung cấp đầy đủ thông tin về biên lỗi, diện tích ảnh hưởng hoặc giải thích cho người vận hành.")
    add_body(doc, "Đề tài kết hợp detection, segmentation và giao tiếp ngôn ngữ tự nhiên thành một pipeline thống nhất. Đầu ra không chỉ là tọa độ lỗi mà còn gồm mask, heatmap, mức độ, khuyến nghị và khả năng hỏi đáp theo ngữ cảnh lần quét.")
    add_heading(doc, "1.2. Bài toán", 2)
    add_body(doc, "Với một ảnh sản phẩm và loại sản phẩm do người dùng chọn, hệ thống cần xác định có vùng lỗi hay không, định vị vùng lỗi, phân vùng chính xác theo pixel, tính diện tích ảnh hưởng và diễn giải kết quả thành thông tin có ích cho QC. Hệ thống phải hoạt động trên nhiều nhóm sản phẩm có hình dạng và đặc trưng bề mặt khác nhau.")
    add_heading(doc, "1.3. Mục tiêu", 2)
    add_bullets(doc, [
        "Xây dựng mô-đun phát hiện lỗi bằng YOLO theo từng dòng sản phẩm.",
        "Huấn luyện mô hình YOLOv8-Seg một lớp bất thường cho Cable, Capsule, Metal Nut, Screw và tích hợp mô hình Tile có sẵn.",
        "Sinh mask, heatmap, số pixel lỗi và tỷ lệ diện tích ảnh hưởng.",
        "Xây dựng web Flask hiển thị kết quả và hỗ trợ hội thoại kiểm định.",
        "Đánh giá mô hình bằng Precision, Recall, Mask mAP50 và Mask mAP50-95.",
    ])
    add_heading(doc, "1.4. Phạm vi và đóng góp", 2)
    add_body(doc, "Phạm vi dữ liệu gồm năm nhóm MVTec AD đã có trong repository. Mỗi mô hình segmentation hiện học một lớp bất thường chung theo sản phẩm, chưa phân biệt chi tiết crack, scratch, bent hoặc missing wire. Đóng góp chính là pipeline end-to-end có khả năng tự chọn model, fallback minh bạch, tạo trực quan hóa và cung cấp giao diện hỏi đáp.")
    add_callout(doc, "Lưu ý phạm vi", "Đây là prototype nghiên cứu. Kết quả validation không đồng nghĩa với độ chính xác tuyệt đối trong môi trường nhà máy; ánh sáng, camera, vật liệu và phân phối dữ liệu thực tế có thể làm thay đổi hiệu năng.")
    doc.add_page_break()

    add_heading(doc, "CHƯƠNG 2. CƠ SỞ LÝ THUYẾT", 1)
    add_heading(doc, "2.1. Phát hiện và phân vùng lỗi", 2)
    add_body(doc, "Object detection dự đoán nhãn, độ tin cậy và bounding box. Segmentation đi sâu hơn bằng cách xác định tập pixel thuộc vùng bất thường. Trong đồ án, detection quyết định có lỗi và tạo vùng quan tâm; segmentation cung cấp biên và diện tích chi tiết. Hai tác vụ bổ sung cho nhau thay vì thay thế hoàn toàn.")
    add_heading(doc, "2.2. YOLO và YOLOv8-Seg", 2)
    add_body(doc, "YOLO là họ mô hình một giai đoạn, tối ưu cho suy luận nhanh. Biến thể segmentation bổ sung nhánh dự đoán mask cho từng instance. Đồ án dùng checkpoint YOLOv8n-Seg tiền huấn luyện rồi fine-tune trên polygon chuyển đổi từ ground-truth mask. Cấu hình chính gồm ảnh 640 x 640, batch size 4, tối đa 60 epoch, AMP và early stopping.")
    add_heading(doc, "2.3. U-Net và lý do không chọn làm mô hình chính", 2)
    add_body(doc, "U-Net sử dụng kiến trúc encoder-decoder đối xứng và skip connection để kết hợp ngữ cảnh với thông tin không gian [2]. Repository có một checkpoint U-Net cho Metal Nut, nhưng kiểm thử cho thấy kết quả phụ thuộc mạnh vào threshold và bỏ sót nhiều pixel lỗi. Do đó phiên bản web hiện ưu tiên YOLOv8-Seg cho toàn bộ sản phẩm; U-Net chỉ được giữ trong mã nguồn để tham khảo phương pháp.")
    add_heading(doc, "2.4. Heatmap", 2)
    add_body(doc, "Heatmap trong đồ án được tạo từ bản đồ xác suất segmentation và bảng màu JET. Alpha tại mỗi pixel tỷ lệ với xác suất, vì vậy màu chỉ phủ mạnh ở vùng có bằng chứng bất thường. Heatmap này là trực quan hóa từ đầu ra segmentation, không phải Grad-CAM và không được xem là một mô hình giải thích nhân quả.")
    add_heading(doc, "2.5. AI đa phương thức và hỏi đáp", 2)
    add_body(doc, "Khái niệm đa phương thức được thể hiện qua việc kết hợp dữ liệu ảnh, kết quả detection, mask, số liệu định lượng và câu hỏi văn bản. CLIP là một hướng tiếp cận học biểu diễn ảnh-văn bản chung [3]. Trong implementation, hệ thống hỗ trợ encoder ảnh/văn bản và fusion thử nghiệm; luồng chat thực tế ưu tiên Gemini khi có API key, đồng thời có bộ fallback theo ngữ cảnh tiếng Việt để trả lời nhanh khi dịch vụ ngoài không sẵn sàng.")
    add_heading(doc, "2.6. Chỉ số đánh giá", 2)
    add_bullets(doc, [
        "Precision: tỷ lệ dự đoán lỗi đúng trên tổng số dự đoán lỗi.",
        "Recall: tỷ lệ vùng lỗi được phát hiện trên tổng số vùng lỗi thực tế.",
        "IoU: mức giao nhau giữa mask dự đoán và mask ground truth chia cho hợp của hai mask.",
        "mAP50: trung bình Average Precision tại IoU bằng 0,50.",
        "mAP50-95: trung bình mAP trên các ngưỡng IoU từ 0,50 đến 0,95, nghiêm ngặt hơn mAP50.",
    ])
    doc.add_page_break()

    add_heading(doc, "CHƯƠNG 3. PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG", 1)
    add_heading(doc, "3.1. Yêu cầu chức năng", 2)
    add_numbers(doc, [
        "Người dùng chọn loại sản phẩm và tải ảnh JPG, JPEG hoặc PNG.",
        "Backend chạy detector tương ứng và xác định PASS/FAIL.",
        "Nếu có lỗi, backend chạy segmentation, sinh mask và heatmap.",
        "Hệ thống tính confidence, số pixel, tỷ lệ diện tích và severity.",
        "Kết quả được lưu thành context để AI tạo báo cáo và trả lời câu hỏi nối tiếp.",
        "Frontend hiển thị ma trận ảnh, báo cáo, dashboard và lịch sử kiểm định.",
    ])
    add_heading(doc, "3.2. Kiến trúc tổng thể", 2)
    add_picture(doc, ASSET_DIR / "pipeline.png", "Hình 3.1. Pipeline xử lý của hệ thống", 6.3)
    add_body(doc, "Cấu hình model detection nằm trong MODEL_PATHS và CONF_THRESHOLDS. Mô-đun segmentation tự tìm checkpoint trong models/<product>/seg_weights/best.pt. Nếu không tìm được model hoặc model không trả mask, hệ thống dùng bbox fallback và trả mask_source để frontend phân biệt rõ nguồn dữ liệu.")
    add_heading(doc, "3.3. Luồng dữ liệu", 2)
    add_data_table(doc, ["Bước", "Đầu vào", "Xử lý", "Đầu ra"], [
        ("1", "Ảnh + loại sản phẩm", "Chọn detector", "Model, threshold"),
        ("2", "Ảnh", "YOLO detection", "BBox, nhãn, confidence"),
        ("3", "Ảnh + trạng thái FAIL", "YOLOv8-Seg", "Mask, probability"),
        ("4", "Mask + probability", "Đếm pixel, heatmap", "Area %, heat image"),
        ("5", "Toàn bộ context", "Reasoning/VQA", "Caption, nguyên nhân, khuyến nghị"),
    ], [800, 1900, 3000, 3660])
    add_heading(doc, "3.4. Thiết kế quyết định chất lượng", 2)
    add_body(doc, "Chất lượng được đặt PASS khi detector không trả vùng lỗi và FAIL khi có ít nhất một detection. Severity được suy ra từ số vùng lỗi và tỷ lệ mask: CRITICAL khi diện tích lớn hơn 15% hoặc có trên bốn vùng; HIGH khi diện tích lớn hơn 5% hoặc có ít nhất hai vùng; còn lại là MEDIUM. PASS được gán LOW.")
    add_heading(doc, "3.5. Thiết kế AI hỏi đáp", 2)
    add_body(doc, "Context gồm sản phẩm, chất lượng, loại lỗi, severity, confidence, diện tích, bounding box, mask source, nguyên nhân và khuyến nghị. Prompt yêu cầu AI phân biệt dữ liệu quan sát với kiến thức chung, không bịa số liệu và trả lời ưu tiên kết luận. Fallback dùng chuẩn hóa Unicode để hiểu câu có dấu, không dấu và các intent như vị trí, nguyên nhân, mức độ, xử lý, mask hoặc heatmap.")
    doc.add_page_break()

    add_heading(doc, "CHƯƠNG 4. XÂY DỰNG VÀ HUẤN LUYỆN", 1)
    add_heading(doc, "4.1. Công nghệ và môi trường", 2)
    add_data_table(doc, ["Thành phần", "Công nghệ / cấu hình"], [
        ("Ngôn ngữ", "Python"),
        ("Deep learning", "PyTorch 2.5.1 + CUDA 12.1, Ultralytics"),
        ("Xử lý ảnh", "OpenCV, NumPy"),
        ("Backend", "Flask"),
        ("Frontend", "HTML, CSS, JavaScript"),
        ("GPU huấn luyện", "NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM"),
        ("Dữ liệu", "MVTec AD: Cable, Capsule, Metal Nut, Screw, Tile"),
    ], [2500, 6860])
    add_heading(doc, "4.2. Chuẩn bị dữ liệu", 2)
    add_body(doc, "MVTec AD cung cấp ảnh good, ảnh lỗi và mask pixel-level [1]. Đồ án tái sử dụng mask để xây dựng bài toán supervised segmentation. Mỗi thư mục defect được ghép với ảnh tương ứng; contour ngoài được trích xuất, xấp xỉ polygon và chuẩn hóa tọa độ sang [0, 1]. Ảnh good có file label rỗng.")
    add_data_table(doc, ["Sản phẩm", "Mask lỗi gốc", "Ảnh good train", "Train seg", "Val seg"], [
        ("Cable", 92, 224, 148, 36),
        ("Capsule", 109, 219, 174, 44),
        ("Metal Nut", 93, 220, 148, 38),
        ("Screw", 119, 320, 188, 50),
        ("Tile", 84, 230, "Dataset có sẵn", "Dataset có sẵn"),
    ], [1900, 1700, 1900, 1900, 1960])
    add_body(doc, "Đối với bốn dataset mới, số ảnh positive và good được cân bằng 1:1. Khoảng 20% mẫu positive được dành cho validation theo từng nhóm lỗi. Vì MVTec AD vốn được thiết kế cho anomaly detection không giám sát, cách chia này cần được mô tả rõ khi so sánh với nghiên cứu khác.")
    add_heading(doc, "4.3. Cấu hình huấn luyện", 2)
    add_data_table(doc, ["Tham số", "Giá trị"], [
        ("Model khởi tạo", "yolov8n-seg.pt"),
        ("Epoch", "60"),
        ("Kích thước ảnh", "640 x 640"),
        ("Batch size", "4"),
        ("Device", "CUDA:0"),
        ("Optimizer", "Auto (Ultralytics)"),
        ("Mask ratio", "2"),
        ("Augmentation", "flip, scale, translate, mosaic nhẹ"),
        ("Early stopping patience", "30"),
    ], [2600, 6760])
    add_heading(doc, "4.4. Tích hợp inference", 2)
    add_body(doc, "Mô-đun src/segmentation/inference.py cung cấp một giao diện thống nhất. Model được cache theo đường dẫn để tránh tải lại ở mỗi request. Confidence segmentation được hiệu chỉnh theo sản phẩm: Cable 0,05; Capsule 0,04; Metal Nut 0,15; Screw 0,05; Tile 0,15. Detection đóng vai trò gate, do đó ảnh PASS không chạy segmentation lỗi.")
    add_heading(doc, "4.5. Tạo heatmap và báo cáo", 2)
    add_body(doc, "Mask nhị phân được lưu riêng để tính diện tích. Bản đồ xác suất được tô bằng COLORMAP_JET và blend theo alpha không gian; background không có xác suất giữ gần ảnh gốc. Backend trả đường dẫn ảnh, metric, nguồn mask và context AI dưới dạng JSON cho frontend.")
    doc.add_page_break()

    add_heading(doc, "CHƯƠNG 5. KẾT QUẢ VÀ ĐÁNH GIÁ", 1)
    add_heading(doc, "5.1. Kết quả segmentation", 2)
    add_data_table(doc, ["Sản phẩm", "Precision", "Recall", "Mask mAP50", "Mask mAP50-95"], [
        ("Cable", "0,689", "0,613", "0,641", "0,340"),
        ("Capsule", "0,644", "0,552", "0,547", "0,209"),
        ("Metal Nut", "0,919", "0,873", "0,915", "0,648"),
        ("Screw", "0,955", "0,444", "0,591", "0,265"),
    ], [1900, 1700, 1700, 2030, 2030])
    add_picture(doc, ASSET_DIR / "segmentation_metrics.png", "Hình 5.1. So sánh metric validation của bốn mô hình YOLOv8-Seg", 6.25)
    add_body(doc, "Metal Nut đạt kết quả tốt nhất ở cả Precision, Recall và mAP. Screw có Precision cao nhưng Recall thấp, nghĩa là dự đoán được đưa ra thường đúng nhưng mô hình còn bỏ sót vùng lỗi. Cable và Capsule ở mức trung bình; Capsule có mAP50-95 thấp, cho thấy biên mask chưa ổn định ở các ngưỡng IoU nghiêm ngặt.")
    add_picture(doc, ASSET_DIR / "training_curves.png", "Hình 5.2. Đường cong Mask mAP50 theo epoch", 6.25)
    add_heading(doc, "5.2. Kết quả trực quan", 2)
    add_picture(doc, ASSET_DIR / "metal_nut_demo.png", "Hình 5.3. Ví dụ Metal Nut: ảnh gốc, detection, mask và heatmap", 5.9)
    add_body(doc, "Ví dụ cho thấy detection cung cấp vùng bao, trong khi segmentation bám theo vùng bất thường và heatmap nhấn mạnh khu vực có xác suất cao. Số pixel trắng của mask được dùng trực tiếp để tính tỷ lệ ảnh hưởng, thay cho công thức ước lượng từ bounding box.")
    add_heading(doc, "5.3. Thời gian suy luận", 2)
    add_data_table(doc, ["Sản phẩm", "Detection (ms)", "Segmentation (ms)", "Tổng (ms)"], [
        ("Cable", "9,7", "39,5", "49,2"),
        ("Capsule", "9,7", "14,6", "24,3"),
        ("Metal Nut", "8,3", "12,8", "21,1"),
        ("Screw", "8,8", "21,9", "30,7"),
        ("Tile", "10,0", "13,6", "23,5"),
    ], [2200, 2300, 2600, 2260])
    add_body(doc, "Số liệu là trung vị ba lần chạy sau warm-up trên RTX 4050 Laptop GPU, không bao gồm thời gian tải model, gọi Gemini, truyền mạng hoặc render frontend. Vì vậy đây là benchmark tương đối cho môi trường thử nghiệm, không phải SLA triển khai.")
    add_heading(doc, "5.4. Kiểm thử chức năng", 2)
    add_data_table(doc, ["Ca kiểm thử", "Kết quả mong đợi", "Trạng thái"], [
        ("Upload ảnh hợp lệ", "Backend đọc ảnh và trả JSON", "Đạt"),
        ("Ảnh PASS", "Mask rỗng, diện tích 0%", "Đạt"),
        ("Ảnh FAIL", "Có detection, mask và heatmap", "Đạt"),
        ("Thiếu model segmentation", "BBox fallback, ghi rõ nguồn", "Đạt"),
        ("Hỏi vị trí lỗi", "Trả bbox và mô tả tương đối", "Đạt"),
        ("Không có Gemini API key", "Dùng contextual rule fallback", "Đạt"),
    ], [2600, 4960, 1800])
    add_heading(doc, "5.5. Hạn chế", 2)
    add_bullets(doc, [
        "Segmentation hiện là binary theo sản phẩm, chưa phân biệt loại lỗi chi tiết.",
        "Kết quả end-to-end phụ thuộc detector; detector bỏ sót thì segmentation không được kích hoạt.",
        "Dữ liệu được chia lại từ MVTec AD để huấn luyện có giám sát, chưa có tập dữ liệu nhà máy độc lập.",
        "Screw Recall còn thấp; Capsule và Cable cần thêm dữ liệu hoặc tinh chỉnh augmentation.",
        "AI suy luận nguyên nhân chỉ là hỗ trợ quyết định, không thay thế kiểm tra quy trình và phân tích nguyên nhân gốc.",
    ])
    doc.add_page_break()

    add_heading(doc, "CHƯƠNG 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", 1)
    add_heading(doc, "6.1. Kết luận", 2)
    add_body(doc, "Đồ án đã xây dựng được một pipeline kiểm định ảnh công nghiệp có khả năng phát hiện, phân vùng, trực quan hóa và diễn giải kết quả. Hệ thống hỗ trợ năm nhóm sản phẩm và tích hợp bốn checkpoint YOLOv8-Seg mới. Web Flask kết nối các mô-đun thành quy trình sử dụng được, đồng thời duy trì fallback để hệ thống không dừng khi thiếu dịch vụ AI hoặc checkpoint segmentation.")
    add_body(doc, "Kết quả validation xác nhận tính khả thi của hướng tiếp cận, đặc biệt với Metal Nut. Tuy nhiên, khoảng cách giữa benchmark và vận hành thực tế vẫn cần được đánh giá bằng dữ liệu độc lập, kiểm thử camera/ánh sáng và theo dõi sai lệch theo thời gian.")
    add_heading(doc, "6.2. Hướng phát triển", 2)
    add_numbers(doc, [
        "Xây dựng YOLOv8-Seg đa lớp để phân biệt crack, scratch, bent, flip, missing wire và các loại lỗi khác.",
        "Thu thập dữ liệu thực tế từ camera dây chuyền và tạo tập test độc lập chưa xuất hiện trong huấn luyện.",
        "Tối ưu Recall cho Screw và mAP50-95 cho Capsule bằng augmentation có kiểm soát, loss phù hợp và model lớn hơn.",
        "Hiệu chỉnh threshold bằng precision-recall curve và calibration theo chi phí bỏ sót/sai cảnh báo.",
        "Lưu lịch sử kiểm định vào cơ sở dữ liệu, xây dashboard theo thời gian và cảnh báo drift.",
        "Đánh giá LLM/VQA bằng bộ câu hỏi chuẩn, kiểm soát hallucination và bổ sung truy xuất tài liệu SOP.",
        "Triển khai ONNX/TensorRT hoặc edge device khi cần giảm độ trễ và tăng tính ổn định.",
    ])
    add_callout(doc, "Định hướng phiên bản 2", "Giữ model binary hiện tại làm baseline; tạo dataset và checkpoint multi-class riêng để so sánh công bằng trước khi thay model trong web.")
    doc.add_page_break()

    add_heading(doc, "TÀI LIỆU THAM KHẢO", 1)
    refs = [
        "[1] P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, “MVTec AD – A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection,” CVPR, 2019. https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html",
        "[2] O. Ronneberger, P. Fischer, T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” MICCAI, 2015. https://arxiv.org/abs/1505.04597",
        "[3] A. Radford et al., “Learning Transferable Visual Models From Natural Language Supervision,” ICML, 2021. https://proceedings.mlr.press/v139/radford21a.html",
        "[4] A. Vaswani et al., “Attention Is All You Need,” NeurIPS, 2017. https://papers.nips.cc/paper/7181-attention-is-all-you-need",
        "[5] Ultralytics, “Instance Segmentation Documentation.” https://docs.ultralytics.com/tasks/segment/",
        "[6] MVTec Software GmbH, “MVTec AD Industrial Anomaly Detection Dataset.” https://www.mvtec.com/research-teaching/datasets/mvtec-ad",
        "[7] OpenCV, “Open Source Computer Vision Library.” https://opencv.org/",
        "[8] Pallets Projects, “Flask Documentation.” https://flask.palletsprojects.com/",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        r = p.add_run(ref)
        set_run_font(r, size=10.5)

    doc.add_page_break()
    add_heading(doc, "PHỤ LỤC A. HƯỚNG DẪN CHẠY DEMO", 1)
    add_numbers(doc, [
        "Kích hoạt virtual environment hoặc dùng Python đã cài đủ requirements.",
        "Nếu dùng Gemini, cấu hình biến môi trường GEMINI_API_KEY trước khi khởi động.",
        "Chạy lệnh: python -m src.app.app.",
        "Mở http://127.0.0.1:5000, chọn loại sản phẩm và tải ảnh.",
        "Quan sát ảnh gốc, detection, mask, heatmap và báo cáo; sau đó đặt câu hỏi trong khung chat.",
    ])
    add_heading(doc, "Ảnh demo đề xuất", 2)
    add_data_table(doc, ["Tình huống", "Đường dẫn"], [
        ("PASS Metal Nut", "models/metal_nut/seg_dataset/images/val/good_004.png"),
        ("FAIL Metal Nut", "models/metal_nut/seg_dataset/images/val/flip_005.png"),
        ("FAIL Cable", "models/cable/seg_dataset/images/val/combined_008.png"),
        ("FAIL Capsule", "models/capsule/seg_dataset/images/val/faulty_imprint_003.png"),
        ("FAIL Screw", "models/screw/seg_dataset/images/val/scratch_head_007.png"),
        ("FAIL Tile", "models/tile/seg_dataset/images/val/oil_015.png"),
    ], [2400, 6960])
    add_heading(doc, "Câu hỏi demo", 2)
    add_bullets(doc, [
        "Sản phẩm này bị gì?",
        "Lỗi nằm ở vị trí nào?",
        "Mức độ có nghiêm trọng không?",
        "QC nên xử lý như thế nào?",
        "Mask và heatmap có ý nghĩa gì?",
    ])

    doc.add_page_break()
    add_heading(doc, "PHỤ LỤC B. CẤU TRÚC MÃ NGUỒN CHÍNH", 1)
    add_data_table(doc, ["Thư mục / tệp", "Vai trò"], [
        ("src/app/app.py", "Flask API, xử lý upload, reasoning và VQA"),
        ("src/detection/predict_yolo.py", "Tải detector, suy luận và vẽ bounding box"),
        ("src/segmentation/inference.py", "Chọn model YOLOv8-Seg, mask và fallback"),
        ("src/utils/visualization.py", "Overlay mask và heatmap"),
        ("src/utils/mvtec/segmentation/", "Chuẩn bị dữ liệu và huấn luyện segmentation"),
        ("src/multimodal/", "Encoder, fusion, captioning và VQA thử nghiệm"),
        ("models/<product>/weights/", "Checkpoint detection"),
        ("models/<product>/seg_weights/", "Checkpoint segmentation dùng cho web"),
    ], [3100, 6260])
    add_callout(doc, "Trước khi nộp", "Điền thông tin trang bìa, cập nhật mục lục trong Word bằng Ctrl+A rồi F9, kiểm tra quy định định dạng của khoa và thay đổi tên trường/khoa theo mẫu chính thức.", fill="FFF4CE")

    core = doc.core_properties
    core.title = "Báo cáo đồ án Industrial Defect Detection Multimodal AI"
    core.subject = "Phát hiện, phân vùng lỗi và hỏi đáp kiểm định công nghiệp"
    core.author = "[HỌ VÀ TÊN SINH VIÊN]"
    core.keywords = "YOLOv8-Seg, MVTec AD, industrial defect, multimodal AI"

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    generate_assets()
    path = build_document()
    print(path)
