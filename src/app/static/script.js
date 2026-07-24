const form = document.getElementById('uploadForm');
const imageInput = document.getElementById('imageInput');
const productSelect = document.getElementById('product');
const fileLabelText = document.getElementById('file-label-text');

const toggleCameraBtn = document.getElementById('toggleCameraBtn');
const cameraStreamZone = document.getElementById('cameraStreamZone');
const fileUploadZone = document.getElementById('fileUploadZone');
const videoFeed = document.getElementById('videoFeed');
const captureBtn = document.getElementById('captureBtn');

let streamInstance = null;
let historyData = JSON.parse(localStorage.getItem('inspectionHistory')) || [];
let activeChatMessages = [];

// =====================================================
// CHART
// =====================================================
const ctx = document.getElementById('realtimeChart').getContext('2d');
const realtimeChart = new Chart(ctx, {
    type: 'line',
    data: {
        labels: ['Khởi động', new Date().toLocaleTimeString('vi-VN')],
        datasets: [
            { label: 'LỖI', data: [0, 0], borderColor: '#f43f5e', backgroundColor: 'rgba(244, 63, 94, 0.02)', borderWidth: 2, tension: 0.3, fill: true },
            { label: 'ĐẠT', data: [0, 0], borderColor: '#10b981', backgroundColor: 'rgba(16, 185, 129, 0.02)', borderWidth: 2, tension: 0.3, fill: true }
        ]
    },
    options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
            y: { beginAtZero: true, grid: { color: '#1e293b' } },
            x: { grid: { display: false } }
        }
    }
});

function syncChartData() {
    if (historyData.length > 0) {
        const sliceData = [...historyData].reverse().slice(-7);
        realtimeChart.data.labels = sliceData.map(item => item.time.split(' ')[1] || item.time);
        realtimeChart.data.datasets[0].data = sliceData.map(item => item.quality === 'FAIL' ? item.defectCount || 1 : 0);
        realtimeChart.data.datasets[1].data = sliceData.map(item => item.quality === 'PASS' ? 1 : 0);
        realtimeChart.update();
    }
}

// =====================================================
// UPLOAD + DRAG DROP
// =====================================================
imageInput.addEventListener('change', () => {
    if (imageInput.files.length > 0) {
        fileLabelText.innerText = `Đã chọn: ${imageInput.files[0].name}`;
        fileLabelText.className = "text-xs font-semibold text-blue-400 pointer-events-none";
    }
});

const dropZone = document.getElementById('fileUploadZone').firstElementChild;

['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, preventDefaults, false);
    dropZone.addEventListener(eventName, () => {
        dropZone.classList.add('bg-slate-800', 'border-blue-500');
        dropZone.classList.remove('bg-slate-900', 'border-slate-800');
    }, false);
});

['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, preventDefaults, false);
    dropZone.addEventListener(eventName, () => {
        dropZone.classList.remove('bg-slate-800', 'border-blue-500');
        dropZone.classList.add('bg-slate-900', 'border-slate-800');
    }, false);
});

dropZone.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        imageInput.files = files;
        fileLabelText.innerText = `Đã chọn: ${files[0].name}`;
        fileLabelText.className = "text-xs font-semibold text-blue-400 pointer-events-none";
    }
}, false);

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

// =====================================================
// CAMERA
// =====================================================
toggleCameraBtn.addEventListener('click', async () => {
    if (cameraStreamZone.classList.contains('hidden')) {
        try {
            streamInstance = await navigator.mediaDevices.getUserMedia({ video: true });
            videoFeed.srcObject = streamInstance;
            cameraStreamZone.classList.remove('hidden');
            fileUploadZone.classList.add('hidden');
            toggleCameraBtn.innerText = "Đóng Camera";
        } catch (err) {
            alert("Không mở được camera: " + err.message + "\nHãy kiểm tra quyền Camera trong Chrome/Windows.");
        }
    } else {
        stopCamera();
    }
});

function stopCamera() {
    if (streamInstance) {
        streamInstance.getTracks().forEach(track => track.stop());
    }

    cameraStreamZone.classList.add('hidden');
    fileUploadZone.classList.remove('hidden');
    toggleCameraBtn.innerText = "Bật Live Camera giám sát";
}

captureBtn.addEventListener('click', () => {
    const canvas = document.createElement('canvas');
    canvas.width = videoFeed.videoWidth;
    canvas.height = videoFeed.videoHeight;
    canvas.getContext('2d').drawImage(videoFeed, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(async (blob) => {
        const fd = new FormData();
        fd.append('image', blob, 'capture.jpg');
        fd.append('product', productSelect.value);
        await sendInspectionData(fd);
    }, 'image/jpeg');
});

// =====================================================
// DASHBOARD
// =====================================================
function updateDashboard() {
    const total = historyData.length;
    const pass = historyData.filter(x => x.quality === 'PASS').length;
    const fail = historyData.filter(x => x.quality === 'FAIL').length;
    const rate = total ? ((fail / total) * 100).toFixed(1) : 0;

    document.getElementById('kpi_total').innerText = total;
    document.getElementById('kpi_pass').innerText = pass;
    document.getElementById('kpi_fail').innerText = fail;
    document.getElementById('kpi_rate').innerText = `${rate}%`;

    if (total > 0) {
        const products = historyData.map(h => h.product);
        const uniqueProducts = [...new Set(products)];
        const mostFrequent = uniqueProducts.sort((a, b) => products.filter(v => v === a).length - products.filter(v => v === b).length).pop() || "-";

        document.getElementById('kpi_frequent_prod').innerText = mostFrequent.toUpperCase();

        const defectLabels = historyData
            .filter(h => h.quality === 'FAIL')
            .map(h => h.defectLabel || 'defect');

        if (defectLabels.length > 0) {
            const uniqueDefects = [...new Set(defectLabels)];
            const commonDefect = uniqueDefects.sort((a, b) => defectLabels.filter(v => v === a).length - defectLabels.filter(v => v === b).length).pop();
            document.getElementById('kpi_common_defect').innerText = commonDefect;
        } else {
            document.getElementById('kpi_common_defect').innerText = "Không có";
        }
    } else {
        document.getElementById('kpi_frequent_prod').innerText = "-";
        document.getElementById('kpi_common_defect').innerText = "-";
    }

    syncChartData();
    updateFilterOptions();
}

function updateFilterOptions() {
    const filterProduct = document.getElementById('filterProduct');
    const filterQuality = document.getElementById('filterQuality');

    const selectedProduct = filterProduct.value;
    const selectedQuality = filterQuality.value;

    const products = [...new Set(historyData.map(h => h.product))];

    filterProduct.innerHTML = '<option value="all">Tất cả hàng hóa</option>' +
        products.map(p => `<option value="${p}">${p}</option>`).join('');

    filterQuality.innerHTML = `
        <option value="all">Tất cả trạng thái</option>
        <option value="PASS">PASS</option>
        <option value="FAIL">FAIL</option>
    `;

    filterProduct.value = products.includes(selectedProduct) ? selectedProduct : 'all';
    filterQuality.value = ['all', 'PASS', 'FAIL'].includes(selectedQuality) ? selectedQuality : 'all';
}

function getFilteredHistory() {
    const product = document.getElementById('filterProduct').value;
    const quality = document.getElementById('filterQuality').value;

    return historyData.filter(item => {
        const okProduct = product === 'all' || item.product === product;
        const okQuality = quality === 'all' || item.quality === quality;
        return okProduct && okQuality;
    });
}

function renderHistory() {
    const tbody = document.getElementById('historyBody');
    const data = getFilteredHistory();

    tbody.innerHTML = data.map((item, idx) => {
        const isPass = item.quality === 'PASS';
        const clr = isPass ? 'text-emerald-400' : 'text-rose-400';

        return `
            <tr class="hover:bg-slate-900 border-b border-slate-900">
                <td class="p-2 font-mono text-[11px]">${item.time.split(' ')[1] || item.time}</td>
                <td class="p-2 font-bold">${item.product}</td>
                <td class="p-2 ${clr} font-black">${item.quality}</td>
                <td class="p-2">${item.defectCount}</td>
                <td class="p-2 text-right">
                    <button data-index="${historyData.indexOf(item)}" class="view-detail-btn px-2 py-0.5 bg-slate-800 border border-slate-700 text-[11px] rounded text-blue-400 cursor-pointer">
                        Chi tiết
                    </button>
                </td>
            </tr>
        `;
    }).join('');

    document.querySelectorAll('.view-detail-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const item = historyData[Number(btn.dataset.index)];
            loadHistoryDetail(item);
        });
    });
}

async function sendInspectionData(formData) {
    const captionEl = document.getElementById('caption');
    captionEl.innerText = "Hệ thống AI đang thực thi chu trình quét...";
    captionEl.classList.add('animate-pulse', 'text-blue-400');

    try {
        const res = await fetch('/upload', { method: 'POST', body: formData });
        const data = await res.json();

        captionEl.classList.remove('animate-pulse', 'text-blue-400');

        if (data.error) {
            captionEl.innerText = "- Có lỗi xảy ra -";
            alert(data.error);
            return;
        }

        showImage('orig', data.orig_image);
        showImage('det', data.det_image);
        showImage('mask', data.mask_image);
        showImage('heat', data.heat_image);
        updateMaskSource(data.mask_source, data.mask_is_fallback);

        updateStatus(data.quality, data.severity);
        captionEl.innerText = data.caption || 'AI inspection completed.';

        updateReport(data);

        window.currentFile = data.filename;
        window.currentProduct = data.product;

        activeChatMessages = [
            { role: 'assistant', content: `Hệ thống AI đã quét xong sản phẩm [${data.product.toUpperCase()}]. Kết quả: ${data.quality}. Mức độ: ${data.severity}. Hãy đặt câu hỏi nếu cần biện luận sâu.` }
        ];

        renderChatWindow();
        addHistory(data);
    } catch (err) {
        captionEl.classList.remove('animate-pulse', 'text-blue-400');
        captionEl.innerText = "- Thất bại trong việc kết nối hệ thống -";
        console.error(err);
    }
}

function updateMaskSource(source, isFallback = false) {
    const el = document.getElementById('mask_source');
    if (!el) return;

    const labels = {
        yolov8_seg: 'YOLOv8-Seg',
        unet: 'U-Net',
        bbox_fallback: 'BBox fallback',
        no_defect: 'Không có lỗi'
    };
    el.innerText = `(${labels[source] || source || 'N/A'})`;
    el.className = isFallback ? 'text-amber-500' : 'text-emerald-500';
}

function updateReport(data) {
    document.getElementById('rep_product').innerText = data.product.toUpperCase();
    document.getElementById('rep_defect_type').innerText = data.defect_label || 'none';
    document.getElementById('rep_defect_location').innerText =
        data.defect_locations?.length
            ? [...new Set(data.defect_locations)].join(', ')
            : 'Không phát hiện vùng lỗi';
    document.getElementById('rep_conf').innerText = `${(data.max_confidence * 100).toFixed(1)}%`;
    document.getElementById('rep_pixels').innerText = data.defect_pixels.toLocaleString();
    document.getElementById('rep_area_percent').innerText = `${data.defect_area_percent}%`;

    const rBadge = document.getElementById('report_badge');
    rBadge.innerText = data.quality;
    rBadge.className = data.quality === 'PASS'
        ? "px-2 py-0.5 rounded text-[10px] font-bold bg-emerald-950 border border-emerald-800 text-emerald-400"
        : "px-2 py-0.5 rounded text-[10px] font-bold bg-rose-950 border border-rose-800 text-rose-400";

    const sevEl = document.getElementById('rep_severity');
    sevEl.innerText = data.severity;

    if (data.severity === "CRITICAL") {
        sevEl.className = "font-bold text-[10px] px-2 py-0.5 rounded bg-rose-950 border border-rose-700 text-rose-400 animate-pulse";
        sevEl.prepend("🔴 ");
    } else if (data.severity === "HIGH") {
        sevEl.className = "font-bold text-[10px] px-2 py-0.5 rounded bg-orange-950 border border-orange-700 text-orange-400";
        sevEl.prepend("🟠 ");
    } else if (data.severity === "MEDIUM") {
        sevEl.className = "font-bold text-[10px] px-2 py-0.5 rounded bg-amber-950 border border-amber-700 text-amber-400";
        sevEl.prepend("🟡 ");
    } else {
        sevEl.className = "font-bold text-[10px] px-2 py-0.5 rounded bg-emerald-950 border border-emerald-700 text-emerald-400";
        sevEl.prepend("🟢 ");
    }

    const causesUl = document.getElementById('rep_causes');

    if (data.causes && data.causes.length > 0) {
        causesUl.innerHTML = data.causes.map(c => `<li class="text-slate-300 flex items-center gap-1.5"><span class="text-blue-400">✓</span> ${c}</li>`).join('');
    } else {
        causesUl.innerHTML = `<li class="text-emerald-400 flex items-center gap-1.5">✓ Linh kiện đồng đều, đạt chuẩn chất lượng</li>`;
    }

    document.getElementById('rep_recommendation').innerText = data.recommendation;
    renderDefectFeatures(data.defect_features);
}

function renderDefectFeatures(features) {
    const summaryEl = document.getElementById('feature_summary');
    const maskAreaEl = document.getElementById('feature_mask_area');
    const largestEl = document.getElementById('feature_largest');
    const textureEl = document.getElementById('feature_texture');
    const roiCountEl = document.getElementById('feature_roi_count');
    const regionsEl = document.getElementById('feature_regions');
    const roiImagesEl = document.getElementById('feature_roi_images');

    if (!summaryEl || !features) return;

    const regions = features.regions || [];
    const overall = features.overall || {};
    const largestRegion = regions.length
        ? [...regions].sort((a, b) => (b.area_pixels || 0) - (a.area_pixels || 0))[0]
        : null;

    summaryEl.innerText = features.summary || '-';
    maskAreaEl.innerText = `${overall.mask_area_percent || 0}%`;
    largestEl.innerText = largestRegion
        ? `${largestRegion.width}x${largestRegion.height}`
        : '-';
    textureEl.innerText = largestRegion
        ? `${largestRegion.texture_variance}`
        : '-';
    roiCountEl.innerText = `${regions.length}`;

    if (roiImagesEl) {
        if (features.heatmap_region_image) {
            roiImagesEl.innerHTML = `
                <button type="button" data-roi-src="${features.heatmap_region_image}" data-roi-title="Vùng lỗi từ ảnh gốc"
                    class="roi-preview col-span-2 h-32 rounded-lg border border-slate-800 bg-slate-950 overflow-hidden cursor-zoom-in hover:border-cyan-500 transition">
                    <img src="${features.heatmap_region_image}" alt="Vùng lỗi từ ảnh gốc" class="w-full h-full object-contain">
                </button>
            `;
        } else {
            roiImagesEl.innerHTML = `
                <div class="col-span-2 h-20 rounded-lg border border-slate-800 bg-slate-950 flex items-center justify-center text-[10px] text-slate-600">
                    Không có vùng lỗi để tách ảnh
                </div>
            `;
        }

        document.querySelectorAll('.roi-preview').forEach(btn => {
            btn.addEventListener('click', () => {
                modalImg.src = btn.dataset.roiSrc;
                modalTitle.innerText = btn.dataset.roiTitle || 'ROI đặc trưng';
                modal.classList.remove('hidden');
                setTimeout(() => modal.classList.remove('opacity-0'), 10);
            });
        });
    }

    if (!regions.length) {
        regionsEl.innerHTML = `<li class="text-slate-500 italic">- Không có ROI lỗi cục bộ -</li>`;
        return;
    }

    regionsEl.innerHTML = regions.slice(0, 4).map(region => `
        <li class="text-slate-300 leading-relaxed">
            <span class="text-cyan-400 font-bold">#${region.index}</span>
            ${region.label}
            <span class="text-slate-500">|</span>
            ${region.area_percent}% ảnh
            <span class="text-slate-500">|</span>
            edge ${region.edge_density}
            <span class="text-slate-500">|</span>
            RGB [${region.mean_rgb?.join(', ') || '-'}]
        </li>
    `).join('');
}

form.addEventListener('submit', async (e) => {
    e.preventDefault();

    if (!imageInput.files.length) {
        alert('Vui lòng chọn ảnh.');
        return;
    }

    const fd = new FormData();
    fd.append('image', imageInput.files[0]);
    fd.append('product', productSelect.value);

    await sendInspectionData(fd);
});

function updateStatus(val, sev) {
    const big = document.getElementById('quality_big');

    if (val === 'PASS') {
        big.innerHTML = `<span class="mr-2 text-2xl">✅</span> ĐẠT (${sev})`;
        big.className = "h-20 w-full rounded-xl flex items-center justify-center text-xl font-black bg-emerald-950/40 border border-emerald-500/30 text-emerald-400 shadow-sm shadow-emerald-500/5 transition-colors duration-300";
    } else {
        big.innerHTML = `<span class="mr-2 text-2xl animate-bounce">❌</span> LỖI (${sev})`;
        big.className = "h-20 w-full rounded-xl flex items-center justify-center text-xl font-black bg-rose-950/40 border border-rose-500/30 text-rose-400 shadow-sm shadow-rose-500/5 transition-colors duration-300";
    }
}

function showImage(id, src) {
    const img = document.getElementById(id);
    if (!img) return;

    if (src) {
        img.src = src;
        img.classList.remove('hidden');
        img.nextElementSibling?.classList.add('hidden');
    } else {
        img.classList.add('hidden');
        img.nextElementSibling?.classList.remove('hidden');
    }
}

function addHistory(data) {
    historyData.unshift({
        time: new Date().toLocaleString('vi-VN'),
        product: data.product.toUpperCase(),
        quality: data.quality,
        severity: data.severity,
        defectCount: data.defect_count,
        defectLabel: data.defect_label,
        confidence: data.max_confidence,
        defectPixels: data.defect_pixels,
        defectAreaPercent: data.defect_area_percent,
        defectLocations: data.defect_locations || [],
        recommendation: data.recommendation,
        causes: data.causes,
        orig_image: data.orig_image,
        det_image: data.det_image,
        mask_image: data.mask_image,
        heat_image: data.heat_image,
        mask_source: data.mask_source,
        mask_is_fallback: data.mask_is_fallback,
        defectFeatures: data.defect_features
    });

    historyData = historyData.slice(0, 20);
    localStorage.setItem('inspectionHistory', JSON.stringify(historyData));

    updateDashboard();
    renderHistory();
}

function loadHistoryDetail(item) {
    if (!item) return;

    showImage('orig', item.orig_image);
    showImage('det', item.det_image);
    showImage('mask', item.mask_image);
    showImage('heat', item.heat_image);
    updateMaskSource(item.mask_source, item.mask_is_fallback);

    updateStatus(item.quality, item.severity || 'LOW');

    updateReport({
        product: item.product,
        defect_label: item.defectLabel || 'none',
        max_confidence: item.confidence || 0,
        defect_pixels: item.defectPixels || 0,
        defect_area_percent: item.defectAreaPercent || 0,
        defect_locations: item.defectLocations || [],
        quality: item.quality,
        severity: item.severity || 'LOW',
        causes: item.causes || [],
        recommendation: item.recommendation || '-',
        defect_features: item.defectFeatures
    });

    document.getElementById('caption').innerText = "Đang xem lại kết quả từ nhật ký mẻ quét.";
}

// =====================================================
// CHAT / VQA
// =====================================================
function renderChatWindow() {
    const win = document.getElementById('chatHistoryWindow');

    win.innerHTML = activeChatMessages.map(msg => {
        const isUser = msg.role === 'user';
        const bg = isUser
            ? 'bg-blue-600 text-white self-end'
            : 'bg-slate-800 border border-slate-700/60 text-slate-300 self-start';

        return `<div class="max-w-[85%] p-3 rounded-2xl text-xs font-medium leading-relaxed ${bg}">${msg.content}</div>`;
    }).join('');

    win.scrollTop = win.scrollHeight;
}

async function handleChatSubmission() {
    const inp = document.getElementById('question');
    const txt = inp.value.trim();

    if (!window.currentFile) {
        alert("Vui lòng kích hoạt mẻ quét ảnh linh kiện trước khi thực hiện chat biện luận.");
        return;
    }

    if (!txt) return;

    const conversationHistory = [...activeChatMessages];
    activeChatMessages.push({ role: 'user', content: txt });
    inp.value = '';
    renderChatWindow();

    activeChatMessages.push({ role: 'assistant', content: '💬 AI đang phân tích dữ liệu phân đoạn và suy luận câu trả lời...' });
    renderChatWindow();

    try {
        const res = await fetch('/vqa', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                filename: window.currentFile,
                product: window.currentProduct,
                question: txt,
                history: conversationHistory
            })
        });

        const data = await res.json();

        activeChatMessages.pop();
        activeChatMessages.push({
            role: 'assistant',
            content: data.answer || data.error || 'Mô hình không trả về dữ liệu.'
        });
        renderChatWindow();
    } catch (err) {
        activeChatMessages.pop();
        activeChatMessages.push({ role: 'assistant', content: '🚨 Thất bại trong việc kết nối đồng bộ tới máy chủ VQA.' });
        renderChatWindow();
    }
}

document.getElementById('askBtn').addEventListener('click', handleChatSubmission);

document.getElementById('question').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') handleChatSubmission();
});

document.querySelectorAll('.quick-actions button').forEach(btn => {
    btn.addEventListener('click', function () {
        document.getElementById('question').value = this.getAttribute('data-q');
        handleChatSubmission();
    });
});

// =====================================================
// MODAL
// =====================================================
const modal = document.getElementById('imageModal');
const modalImg = document.getElementById('modalImage');
const modalTitle = document.getElementById('modalTitle');

['orig', 'det', 'mask', 'heat'].forEach(id => {
    const imgEl = document.getElementById(id);
    if (!imgEl) return;

    imgEl.classList.add('cursor-zoom-in', 'transition-transform', 'hover:scale-105');

    imgEl.addEventListener('click', function () {
        if (!this.src || this.classList.contains('hidden')) return;

        modalImg.src = this.src;
        modalTitle.innerText = this.parentElement.previousElementSibling.innerText;

        modal.classList.remove('hidden');
        setTimeout(() => modal.classList.remove('opacity-0'), 10);
    });
});

function closeModal() {
    modal.classList.add('opacity-0');
    setTimeout(() => modal.classList.add('hidden'), 300);
}

document.getElementById('closeModalBtn').addEventListener('click', closeModal);

modal.addEventListener('click', (e) => {
    if (e.target === modal) closeModal();
});

document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeModal();
});

document.getElementById('filterProduct').addEventListener('change', renderHistory);
document.getElementById('filterQuality').addEventListener('change', renderHistory);

// Init
updateDashboard();
renderHistory();
