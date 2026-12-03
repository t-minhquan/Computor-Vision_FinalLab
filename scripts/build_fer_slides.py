"""Build the offline FER deck from existing, recorded project evidence."""
import base64
import csv
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / 'src/api/static/evidence/results.json').read_text(encoding='utf-8'))
LABELS = ['Bình thường', 'Vui vẻ', 'Buồn bã', 'Ngạc nhiên', 'Giận dữ', 'Ghê tởm', 'Sợ hãi']
BLUE, PURPLE, ORANGE, GREEN = '#2546c9', '#5f3dc4', '#c2410c', '#237a35'
MODELS = ['HOG–SVM', 'LBP–SVM']
COLORS = [BLUE, PURPLE]
FER2013_URL = 'https://www.kaggle.com/datasets/msambare/fer2013'
REPORT_PDF = 'Nhóm J_Báo cáo-Nhận diện biểu cảm khuôn mặt trong nhiều điều kiện ánh sáng.pdf'

def esc(value):
    return html.escape(str(value), quote=True)

def num(value):
    return f'{value:,}'.replace(',', '.')

def pct(value):
    return f'{value * 100:.2f}'.replace('.', ',') + '%'

def asset(path):
    path = ROOT / path
    mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml'}[path.suffix]
    return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode()

def img(path, alt, cls=''):
    return f'<img class="{cls}" src="{asset(path)}" alt="{esc(alt)}">'

def note(text, cls=''):
    return f'<p class="anno {cls}">{text}</p>'

def block(symbol, title, text):
    return f'<div class="block"><b class="symbol">{symbol}</b><div><h3>{title}</h3><p>{text}</p></div></div>'

def metric(value, label, desc=''):
    return f'<div class="metric"><b>{value}</b><h3>{label}</h3><p>{desc}</p></div>'

def table(headers, rows, highlight=None):
    return '<table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in headers) + '</tr></thead><tbody>' + ''.join(
        f'<tr class="{"highlight" if i == highlight else ""}">' + ''.join(f'<td>{cell}</td>' for cell in row) + '</tr>' for i, row in enumerate(rows)) + '</tbody></table>'

def bar_chart(rows, series, colors, maximum=1, unit='%', y_label='Cảm xúc', height=480):
    """Horizontal, paired bars with a common, explicit zero-based scale."""
    width, left, right, top, bottom = 1040, 200, 1000, 80, height - 60
    step = (bottom - top) / len(rows)
    def x(v):
        return left + (right - left) * v / maximum
    fmt = pct if unit == '%' else lambda v: num(round(v))
    out = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{esc(y_label)}; X: {esc(unit)}">']
    for j, (name, color) in enumerate(zip(series, colors)):
        out.append(f'<rect x="{left + j * 260}" y="8" width="16" height="16" fill="{color}"/><text x="{left + 24 + j * 260}" y="23">{name}</text>')
    out.append(f'<text x="0" y="58" class="axis">Y: {y_label}</text>')
    for t in [0, .25, .5, .75, 1]:
        xx = x(t * maximum)
        out.append(f'<path d="M{xx},{top - 10} V{bottom}" class="gridline"/><text x="{xx}" y="{bottom + 25}" text-anchor="middle" class="tick">{fmt(t * maximum)}</text>')
    for r, (label, values) in enumerate(rows):
        cy = top + (r + .5) * step
        out.append(f'<text x="{left - 16}" y="{cy + 5}" text-anchor="end">{label}</text>')
        bh = min(15, step / (len(values) + 1))
        for j, value in enumerate(values):
            yy = cy + (j - (len(values) - 1) / 2) * (bh + 5) - bh / 2
            out.append(f'<rect x="{left}" y="{yy}" width="{x(value) - left}" height="{bh}" fill="{colors[j]}"><title>{label} · {series[j]}: {fmt(value)}</title></rect>')
    out.append(f'<text x="{(left + right) / 2}" y="{height - 6}" text-anchor="middle" class="axis">X: {("F1 (%)" if y_label == "Cảm xúc" else "Macro F1 (%)") if unit == "%" else "Số ảnh"}</text></svg>')
    return ''.join(out)

def curves(rows, dim=False):
    values = sorted(([int(row[0].replace('Cap ', '').replace('%', '')), *row[1:]] for row in rows if row[0] != 'Ảnh gốc'))
    mx = 20 if dim else 100
    def xx(v):
        return 85 + 690 * v / mx

    def yy(v):
        return 300 - 250 * v
    out = ['<svg viewBox="0 0 850 370" class="chart" role="img" aria-label="Macro F1 theo mức suy giảm">']
    for v in [0, .2, .4, .6, .8, 1]:
        out.append(f'<path d="M85,{yy(v)} H775" class="gridline"/><text x="70" y="{yy(v) + 6}" text-anchor="end" class="tick">{round(v * 100)}%</text>')
    for v in ([0, 5, 10, 15, 20] if dim else [0, 25, 50, 75, 100]):
        out.append(f'<text x="{xx(v)}" y="328" text-anchor="middle" class="tick">{v}</text>')
    for j in range(2):
        out.append(f'<polyline points="{" ".join(f"{xx(v[0])},{yy(v[j + 1])}" for v in values)}" fill="none" stroke="{COLORS[j]}" stroke-width="4"/>')
        for v in values:
            out.append(f'<circle cx="{xx(v[0])}" cy="{yy(v[j + 1])}" r="6" fill="{COLORS[j]}"><title>{MODELS[j]} · {v[0]}: {pct(v[j + 1])}</title></circle>')
    out.append(f'<text x="85" y="25" class="axis">Y: Macro F1 (%)</text><text x="430" y="365" text-anchor="middle" class="axis">X: {"Trần mức xám trung bình" if dim else "Chiều rộng bị che (%)"}</text></svg>')
    return ''.join(out)

slides = []
def slide(group, title, content, source, extra=''):
    slides.append(dict(group=group, title=title, content=content, source=source, extra=extra))

tiles = [(4, 'Dt', 'FER2013', 'blue'), (6, 'Pi', 'Pipeline', 'purple'), (8, 'Il', 'Ánh sáng', 'purple'), (9, 'Lb', 'Spatial LBP', 'purple'), (12, 'Ev', 'Toàn bộ test', 'orange'), (13, 'E1', 'Phân tầng', 'orange'), (16, 'E4', 'Điểm gãy', 'orange'), (17, 'Ui', 'FER Lab', 'green')]
tile_html = '<div class="periodic">' + ''.join(f'<button class="tile {color}" data-go="{page}"><small>{page:02}</small><b>{symbol}</b><span>{name}</span></button>' for page, symbol, name, color in tiles) + '</div>'
slide('FER LAB · BÁO CÁO ĐỒ ÁN', '', '<div class="cover-grid"><div><p class="course">Xử lý ảnh và Thị giác máy tính · UTH</p><h1>Nhận diện<br>biểu cảm<br><span>khuôn mặt.</span></h1><p class="cover-lede">Khảo sát pipeline Spatial LBP–SVM<br>trong điều kiện ánh sáng không đồng đều.</p><p class="micro">FER2013 · Phương pháp truyền thống · Thực nghiệm E1–E4</p></div><div>' + tile_html + '<p class="tile-caption">Tám điểm đọc chính · Chọn một ô để chuyển trang.</p></div></div>', 'README.md · PIPELINE_ARCHITECTURE.md · Kết quả thực nghiệm ngày 25/11/2026', 'cover')

photo_cases = [
    ('even_light', 'Sáng đều', 'Haar trả một khung. HOG và LBP cùng dự đoán Bình thường.'),
    ('side_light', 'Sáng lệch bên', 'Haar trả hai khung. Pipeline dừng trước bước phân loại.'),
    ('backlight', 'Ngược sáng', 'Haar trả 0 khung. Pipeline dừng ở bước tìm mặt.'),
]
light_examples = '<div class="light-examples">' + ''.join(
    '<figure>' + img(f'docs/images/real_photos/{condition}.jpg', f'Ảnh tự chụp P01, {label.lower()}')
    + f'<figcaption><b>{label}</b><p>{result}</p></figcaption></figure>'
    for condition, label, result in photo_cases
) + '</div>'
slide('01 · BÀI TOÁN', 'Cùng một người, ba điều kiện sáng',
      light_examples + note('Cả ba ảnh đều là lượt chụp 01 của P01 với biểu cảm được yêu cầu là <b>Vui vẻ</b>. '
                            'Xem kết quả trên cả 89 ảnh ở trang 24.'),
      'data/real_photos/{even_light,side_light,backlight}/P01_happiness_01.JPG · 20261202_real_photos_frozen_v2/predictions_{hog,lbp}.csv')

emotion_strip = '<div class="emotion-strip">' + ''.join('<figure>' + img(f'src/api/static/assets/{key}.svg', LABELS[i]) + f'<figcaption>{LABELS[i]}</figcaption></figure>' for i, key in enumerate(DATA['classes'])) + '</div>'
slide('01 · MỤC TIÊU', 'Một ảnh khuôn mặt → một trong bảy nhãn', emotion_strip + '<div class="three">' + block('01', 'Đầu vào', 'Ảnh thường có một mặt hoặc ảnh mặt đã cắt sẵn như FER2013.') + block('02', 'Phương pháp', 'Chuẩn hóa ánh sáng → Spatial LBP → SVM kernel RBF.') + block('03', 'Đầu ra', 'Nhãn biểu cảm, vùng xử lý và thời gian xử lý thực tế.') + '</div>' + note('Nhãn mô tả <b>biểu cảm quan sát trên ảnh</b>, không kết luận cảm xúc thực tế hay trạng thái tâm lý.'), 'src/emotion_recognition/svm_fer_classifier.py · src/pipeline.py · Thứ tự lớp theo EMOTIONS')

train = sum(row[0] for row in DATA['distribution'])
test = sum(row[1] for row in DATA['distribution'])
slide('02 · DỮ LIỆU', 'FER2013: ảnh nhỏ, bảy lớp,<br>giữ riêng train và test', '<div class="metrics-grid">' + metric(num(train), 'Ảnh train', 'Nguồn huấn luyện và chia validation.') + metric(num(test), 'Ảnh test', 'Đánh giá cuối, không dùng chọn tham số.') + metric('48 × 48', 'Pixel / ảnh', 'Ảnh xám, khuôn mặt đã cắt.') + '</div><div class="split compact"><div><h3>Hai kích thước, hai mục đích</h3><p>Ảnh gốc 48×48 được resize về 128×128 để dùng chung pipeline.</p></div>' + note('<b>Resize không khôi phục chi tiết đã mất.</b> Nguồn chia tập và quan hệ cùng người chưa được xác minh.') + '</div>', 'data/raw/train · data/raw/test · src/api/static/evidence/results.json · README.md §3')

sample_strip = '<div class="samples">' + ''.join('<figure>' + img(f'src/api/static/evidence/{key}.jpg', f'Ảnh test: {LABELS[i]}') + f'<figcaption>{LABELS[i]}</figcaption></figure>' for i, key in enumerate(DATA['classes'])) + '</div>'
slide('02 · EDA', 'Vui vẻ nhiều mẫu nhất,<br>Ghê tởm ít mẫu nhất', '<div class="split chart-split"><div>' + bar_chart([(LABELS[i], row) for i, row in enumerate(DATA['distribution'])], ['Train', 'Test'], [BLUE, '#777'], 8000, 'ảnh', height=440) + '</div><div class="stack"><div class="large-number">7.215 <span>vs.</span> 436</div><p>Số ảnh train của lớp Vui vẻ và Ghê tởm.</p>' + note('Tập dữ liệu <b>mất cân bằng lớp</b>. Báo cáo cả Macro F1 để mỗi lớp có trọng số ngang nhau.') + '</div></div>' + sample_strip, 'src/api/static/evidence/results.json · Ảnh mẫu cố định trong src/api/static/evidence/')

flow = '<div class="pipeline">' + ''.join(f'<div><span>{i+1:02}</span><b>{a}</b><p>{b}</p></div>' for i, (a, b) in enumerate([('Ảnh đầu vào', 'Upload / camera'), ('Chuẩn bị mặt', 'Xám · 128×128'), ('Ánh sáng', 'Gamma · DoG · Contrast'), ('Đặc trưng', 'Spatial LBP'), ('Phân loại', 'SVM · 7 lớp')])) + '</div>'
slide('03 · KIẾN TRÚC', 'Huấn luyện và suy luận<br>dùng chung cách trích đặc trưng', flow + '<div class="split compact"><div><p class="label">TRAIN</p><p>Ảnh + nhãn → vector đặc trưng → huấn luyện SVM → artifact <code>fer.joblib</code>.</p></div><div><p class="label">INFERENCE</p><p>Frontend → FastAPI → cùng pipeline đặc trưng → model → kết quả hiển thị.</p></div></div>' + note('HOG–SVM là <b>baseline đối chiếu</b>; không đi qua chuỗi chuẩn hóa ánh sáng của nhánh LBP.'), 'src/pipeline.py · src/training/train.py · src/api/main.py')

slide('03 · CHUẨN BỊ ẢNH', 'Ảnh thường cần tìm mặt;<br>FER2013 dùng nguyên vùng ảnh', '<div class="two modes"><div><p class="label">ẢNH THÔNG THƯỜNG</p><h3>Haar Cascade → cắt ROI</h3><p>Chỉ dự đoán khi tìm được đúng một mặt.</p><p>Không có mặt hoặc có nhiều mặt: trả lỗi 422, không tự bỏ detector.</p><code>POST /api/v1/predict</code></div><div><p class="label">ẢNH MẶT ĐÃ CẮT</p><h3>Bỏ detector → dùng toàn ảnh</h3><p>Chuyển xám, resize giống lúc huấn luyện.</p><p>Không xác minh số mặt. Không dùng chế độ này cho ảnh toàn cảnh.</p><code>?cropped_faces=true</code></div></div>' + note('Hai đường vào cùng tạo <b>ảnh xám 128×128</b>. Khung trả về trong chế độ cropped là toàn bộ ảnh gửi lên.'), 'src/pipeline.py: EmotionPipeline.predict · src/preprocessing/face_crop.py · README.md §2')

slide('03 · CHUẨN HÓA ÁNH SÁNG', 'Nâng vùng tối, giảm nền sáng,<br>rồi chuẩn hóa tương phản', '<div class="wide-figure">' + img('experiments/results/20261125_191312_E2/intermediate_reference.png', 'Artifact E2: ảnh xám, Gamma, DoG có dấu, contrast và các bin LBP') + '</div><div class="three small-blocks">' + block('γ', 'Gamma = 0,2', 'Nâng vùng tối; nén dải động.') + block('−', 'DoG: σ₁=1, σ₂=4', 'Trừ hai ảnh làm mịn, giữ tính toán có dấu.') + block('≈', 'Contrast: α=0,1; τ=10', 'Chuẩn hóa bền vững rồi nén bằng tanh.') + '</div>' + note('Đây là <b>ảnh trung gian từ artifact E2</b>, không phải minh họa được tạo mới. Biên bóng gắt vẫn có thể tồn tại.'), 'experiments/results/20261125_191312_E2/intermediate_reference.png · src/pipeline.py')

lbp_grid = '<div class="lbp-grid">' + ''.join(f'<i>{"59" if i in [0, 7, 27, 63] else ""}</i>' for i in range(64)) + '</div>'
slide('03 · SPATIAL UNIFORM LBP', '64 vùng × 59 bins<br>thành vector 3.776 chiều', '<div class="split"><div class="lbp-visual">' + lbp_grid + '<p>Ảnh 128×128 → lưới 8×8 → mỗi ô 16×16 pixel.</p></div><div class="stack"><div class="formula">LBP = Σ s(g<sub>p</sub> − g<sub>c</sub>) · 2<sup>p</sup></div>' + block('8/1', 'P = 8, R = 1', 'So sánh pixel trung tâm với tám điểm lân cận.') + block('59', 'Uniform LBP', '58 mẫu có tối đa hai lần chuyển bit; các mẫu còn lại vào bin thứ 59.') + block('L1', 'Giữ cấu trúc không gian', 'Nối 64 histogram, chuẩn hóa L1; không phải histogram LBP toàn ảnh.') + '</div></div>' + note('LBP giữ quan hệ thứ tự dưới phép biến đổi đơn điệu chung; <b>không bảo đảm bất biến với bóng đổ cục bộ.</b>'), 'src/feature_extraction/lbp_descriptor.py · PIPELINE_ARCHITECTURE.md §2.3')

slide('03 · PHÂN LOẠI', 'Phân loại bảy biểu cảm bằng SVM với kernel RBF', '<div class="split"><div class="statement"><b>Đặc trưng thủ công.</b><br>Bộ phân loại học từ nhãn.<div class="formula">K(x, x′) = exp(−γ ‖x − x′‖²)</div></div><div class="stack">' + block('C', 'C = 10', 'Cấu hình mốc: RBF, gamma=scale, class_weight=balanced.') + block('7', 'Phân loại đa lớp', 'scikit-learn SVC, huấn luyện One-vs-One cho bảy nhãn.') + note('API trả <code>emotion</code>, <code>face_box</code>, <code>latency_ms</code>. <b>Không trả xác suất đã hiệu chuẩn.</b>') + '</div></div>', 'src/emotion_recognition/svm_fer_classifier.py · src/training/train.py · docs/PDF_ALIGNMENT_AND_IMPROVEMENT.md §2')

slide('04 · THIẾT KẾ THỰC NGHIỆM', 'Hai mô hình, hai phạm vi đo;<br>không trộn validation với test', '<div class="two modes"><div><p class="label">TOÀN BỘ TEST · E1</p><h3>7.178 ảnh, hai model cố định</h3><p>HOG–SVM đối chiếu Gamma–DoG–Contrast–LBP–SVM.</p><p>Đo Accuracy, Macro F1, F1 từng lớp và ma trận nhầm lẫn.</p><p>E1 chia ba tầng theo chỉ báo mức xám.</p></div><div><p class="label">E2 / E3 · SPLIT PHÁT TRIỂN</p><h3>2.800 train + 700 validation</h3><p>Khảo sát tham số và loại từng thành phần trên một split.</p><p>E4 dùng riêng 350 ảnh test ở các mức suy giảm.</p><p>Không dùng điểm validation để thay điểm toàn test.</p></div></div>' + note('<b>Accuracy</b> đo tỷ lệ đúng toàn bộ. <b>Macro F1</b> là trung bình F1 không trọng số giữa các lớp.'), 'src/api/static/evidence/results.json · experiments/results/*/REPORT.md · E2 protocol.json')

full = DATA['full']
comparison = table(['Pipeline', 'Accuracy', 'Macro F1'], [[MODELS[i], pct(model['accuracy']), pct(model['macro_f1'])] for i, model in enumerate(full)], 0)
slide('04 · TOÀN BỘ TEST', 'HOG đạt 59,77%;<br>LBP đạt 57,84% Accuracy', '<div class="split chart-split"><div>' + bar_chart([(LABELS[i], [m['f1'][i] for m in full]) for i in range(7)], MODELS, COLORS, height=520) + '</div><div class="stack">' + comparison + note('Trên ảnh test gốc, <b>HOG cao hơn cả Accuracy và Macro F1</b>. Chưa thể kết luận pipeline đề xuất tốt hơn baseline.') + '<p class="micro">Cùng 7.178 ảnh test đã cắt mặt · không có lỗi xử lý trong hai lượt đánh giá.</p></div></div>', 'experiments/results/20261125_183000_hog_eval/summary.json · 20261125_165436_fer_eval/summary.json')

slide('04 · E1 · PHÂN TẦNG', 'HOG cao hơn ở cả ba tầng;<br>C1 chỉ có 60 ảnh', '<div class="split chart-split"><div>' + bar_chart([(f'{row[0]} · {num(row[1])} ảnh', row[2:]) for row in DATA['e1']], MODELS, COLORS, height=430, y_label='Tầng mức xám') + '</div><div class="stack">' + table(['Tầng', 'Quy tắc'], [['C1', 'σ ≤ 25 và ≤ 5% pixel dưới mức 40'], ['C2', 'Các ảnh còn lại'], ['C3', 'σ > 50 hoặc > 25% pixel dưới mức 40']]) + note('Đây là <b>tầng heuristic</b> theo mức xám, không phải nhãn ánh sáng được chuyên gia xác nhận.') + '</div></div><p class="micro">Chỉ báo còn nhạy với tóc, nền và góc mặt. Không suy ra quan hệ nhân quả từ chênh lệch giữa các tầng.</p>', 'experiments/results/20261125_190458_E1/tier_metrics.csv · REPORT.md')

variant_labels = {'reference': 'Tham chiếu', 'gamma_0.1': 'Gamma 0,1', 'gamma_0.5': 'Gamma 0,5', 'gamma_1': 'Gamma 1', 'sigma1_1.5': 'DoG σ₁=1,5', 'sigma1_2': 'DoG σ₁=2', 'sigma2_2': 'DoG σ₂=2', 'sigma2_8': 'DoG σ₂=8', 'lbp16_r2': 'LBP P16/R2'}
slide('04 · E2 · KHẢO SÁT THAM SỐ', 'Gamma 0,5 cao nhất<br>trong chín cấu hình đã khảo sát', '<div class="split"><div>' + table(['Cấu hình', 'Accuracy', 'Macro F1'], [[variant_labels[r[0]], pct(r[1]), pct(r[2])] for r in DATA['e2']['rows']], 2) + '</div><div class="stack"><div class="large-number">37,74<span>%</span></div><h3>Macro F1 trên 700 validation</h3><p>Accuracy tương ứng: <b>45,00%</b>.</p>' + note('So với Gamma 0,2 làm mốc, Gamma 0,5 tăng Accuracy từ 43,86% lên 45,00% (thêm 8/700 ảnh đúng) và tăng Macro F1 từ 36,77% lên 37,74%.') + note('Một split, một seed. <b>Chưa chứng minh model Gamma 0,5 tốt hơn trên toàn test.</b>') + '</div></div>', 'experiments/results/20261125_191312_E2/metrics.csv · protocol.json · 2.800 train / 700 validation')

e3_names = ['Đầy đủ', 'Bỏ DoG', 'Bỏ chuẩn hóa ánh sáng', 'LBP toàn ảnh']
slide('04 · E3 · LOẠI THÀNH PHẦN', 'Bỏ DoG làm giảm F1;<br>bỏ toàn bộ chuẩn hóa lại nhích lên', '<div class="split chart-split"><div>' + bar_chart([(e3_names[i], [row[2]]) for i, row in enumerate(DATA['e3'])], ['Macro F1'], [PURPLE], height=430, y_label='Biến thể') + '</div><div class="stack">' + table(['Biến thể', 'Δ Macro F1'], [['Bỏ DoG', '−7,14 điểm %'], ['Bỏ chuẩn hóa', '+0,20 điểm %'], ['LBP toàn ảnh', '−14,47 điểm %']]) + note('<b>Không quy toàn bộ chênh lệch cho một bước.</b> Biểu diễn thay đổi cũng làm gamma=scale của SVM thay đổi.') + '</div></div><p class="micro">Cùng split E2: 2.800 train / 700 validation. Chưa có kiểm định thống kê.</p>', 'experiments/results/20261125_195717_E3/metrics.csv · REPORT.md')

slide('04 · E4 · ĐIỂM GÃY', 'Che trái 25%: LBP dự đoán<br>cả 350 ảnh là Buồn bã', '<div class="two curve-grid"><div><h3>Giảm sáng đồng đều</h3>' + curves(DATA['e4']['dim'], True) + '<p class="micro">Ảnh gốc ngoài trục: HOG ' + pct(DATA['e4']['dim'][0][1]) + ' · LBP ' + pct(DATA['e4']['dim'][0][2]) + '.</p></div><div><h3>Che đen cứng từ bên trái</h3>' + curves(DATA['e4']['mask']) + '<p class="micro"><span class="blue-text">■ HOG–SVM</span> · <span class="purple-text">■ LBP–SVM</span></p></div></div><div class="failure-row">' + img('src/api/static/evidence/failure-examples.png', 'Ba ca lỗi E4: ảnh gốc dự đoán đúng và ảnh suy giảm dự đoán sai') + note('LBP còn <b>4,24% Macro F1</b> khi che trái 25%. Mask đen xóa nội dung và tạo biên cứng; <b>không gọi đây là bóng đổ mềm.</b>') + '</div>', 'experiments/results/20261125_201216_E4/metrics.csv · OBSERVATIONS.md · Cùng 350 ảnh ở mọi mức')

demo_path = 'docs/images/demo/fer-slides-demo.png'
demo_exists = (ROOT / demo_path).is_file()
demo = img(demo_path, 'Ảnh chụp frontend FER Lab hiện tại, nhận diện ảnh và bốn tab điều hướng', 'demo-shot') if demo_exists else img('docs/images/demo/eda-data-1440.png', 'Ảnh chụp thật tab Dữ liệu của FER Lab', 'demo-shot')
slide('05 · DEMO FER LAB', 'Từ ảnh đầu vào đến kết quả;<br>camera có tab riêng', '<div class="split demo-grid"><div>' + demo + '</div><div class="stack">' + block('01', 'Nhận diện', 'Tải hoặc kéo thả ảnh → chọn đúng chế độ → dự đoán.') + block('02', 'Camera', 'Chụp ảnh hoặc nhận diện định kỳ; dừng khi rời tab.') + block('03', 'Dữ liệu & Đánh giá', 'Tên trục, số liệu thật, chọn lớp để liên kết các biểu đồ.') + note('Giữ thông báo lỗi backend; không tạo điểm tin cậy. Ảnh upload <b>không được lưu trên máy chủ</b>.') + '</div></div>', 'src/api/static/index.html · app.js · evidence.js · Ảnh chụp frontend cục bộ, không dùng mock')

slide('05 · KẾT LUẬN', 'Đã có hệ thống chạy được;<br>hiệu quả xử lý ánh sáng còn cần kiểm chứng', '<div class="three conclusion"><div><p class="label">ĐÃ LÀM</p><h3>Từ dữ liệu đến demo</h3><p>Pipeline dùng chung cho train và inference; hai model, E1–E4, giao diện ảnh và camera.</p></div><div><p class="label">CHƯA CHỨNG MINH</p><h3>Chưa vượt baseline</h3><p>HOG cao hơn trên test gốc. Các tầng mức xám và mask đen chưa xác nhận độ bền dưới bóng đổ thực.</p></div><div><p class="label">BƯỚC TIẾP THEO</p><h3>Kiểm tra đúng thách thức</h3><p>Đã đo trên 89 ảnh tự chụp của ba người. Bước tiếp theo là tăng số người và kiểm soát góc mặt khi đổi nguồn sáng.</p></div></div><div class="closing"><b>Biểu cảm trên ảnh ≠ cảm xúc thực tế.</b><button class="real-link" data-go="real-photos">Xem kết quả 89 ảnh tự chụp →</button></div>', 'docs/PDF_ALIGNMENT_AND_IMPROVEMENT.md · PIPELINE_ARCHITECTURE.md · Báo cáo E1–E4')

# Content expansion used once to migrate the original deck into a maintained builder.
original = slides

def page(group, title, content, source):
    return dict(group=group, title=title, content=content, source=source, extra='')

def matrix_table(model, index):
    short = ['BT', 'VV', 'BB', 'NN', 'GD', 'GT', 'SH']
    rows = []
    for j, row in enumerate(model['matrix']):
        total = sum(row)
        cells = []
        for k, count in enumerate(row):
            rate = count / total if total else 0
            tip = f'{MODELS[index]} · Thực tế {LABELS[j]} → dự đoán {LABELS[k]}: {num(count)} ảnh; {pct(rate)} trong hàng'
            cells.append(f'<td style="--cell:{rate:.6f}" data-tip="{esc(tip)}" tabindex="0" aria-label="{esc(tip)}"><span data-count="{num(count)}" data-rate="{pct(rate)}">{num(count)}</span></td>')
        rows.append(f'<tr><th scope="row">{short[j]}</th>{"".join(cells)}</tr>')
    return f'<div><h3>{MODELS[index]}</h3><table class="confusion" style="--matrix-color:{COLORS[index]}"><caption>X: Nhãn dự đoán · Y: Nhãn thực tế</caption><thead><tr><th scope="col">Y / X</th>{"".join(f"<th scope=col>{s}</th>" for s in short)}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'

def top_confusions(model):
    ranked = sorted(((n, j, k) for j, row in enumerate(model['matrix']) for k, n in enumerate(row) if j != k), reverse=True)
    return ' · '.join(f'{LABELS[j]} → {LABELS[k]}: <b>{num(n)}</b>' for n, j, k in ranked[:2])

protocol = page('02 · GIAO THỨC DỮ LIỆU', 'Chọn tham số trên validation;<br>giữ test cho lần đánh giá cuối',
    '<div class="two modes"><div><p class="label">TOÀN BỘ DỮ LIỆU</p><h3>28.709 train / 7.178 test</h3><p>Hai model mốc được đánh giá trên cùng test, cùng chế độ ảnh đã cắt mặt.</p><p>Không cộng hoặc so trực tiếp điểm giữa các phạm vi đo khác nhau.</p></div><div><p class="label">SPLIT PHÁT TRIỂN E2 / E3</p><h3>3.500 ảnh từ train</h3><p>Chia phân tầng: 2.800 train + 700 validation, seed 42. Mọi cấu hình dùng cùng split.</p><p>E4: 350 ảnh test phân tầng, giữ cùng ảnh qua mọi mức suy giảm.</p></div></div>' + note('Phân tầng theo nhãn <b>không đồng nghĩa tách theo danh tính</b>. Quan hệ cùng người và rò rỉ danh tính chưa được xác minh.'),
    'E2 protocol.json / split.csv · E4 OBSERVATIONS.md · docs/PDF_ALIGNMENT_AND_IMPROVEMENT.md')

gamma = page('03 · GAMMA CORRECTION', 'Gamma nhỏ hơn 1 nâng vùng tối;<br>không phục hồi thông tin đã mất',
    '<div class="formula gamma-formula">Iγ = 255 · (I / 255)<sup>γ</sup> &nbsp; · &nbsp; γ = 0,2 ở model mốc</div>' +
    '<div class="wide-figure">' + img('experiments/results/20261125_191312_E2/intermediate_reference.png', 'Ảnh trung gian thật: ảnh xám → Gamma → DoG → Contrast → LBP') + '</div>' +
    '<div class="two"><p>Gamma &lt; 1 nâng các mức xám thấp và nén dải động. Các giá trị 0,1 / 0,5 / 1 được khảo sát riêng trong E2.</p>' + note('Nếu vùng ảnh đã bị clipping hoặc che mất, <b>nâng sáng không tái tạo được biểu cảm</b>.') + '</div>',
    'src/preprocessing/gamma_correction.py · E2 intermediate_reference.png · src/pipeline.py')

dog = page('03 · DOG VÀ CONTRAST', 'DoG giảm nền biến thiên chậm;<br>contrast đưa đặc trưng về cùng thang',
    '<div class="two modes"><div><p class="label">DIFFERENCE OF GAUSSIANS</p><div class="formula">D = Gσ₁ * Iγ − Gσ₂ * Iγ</div><p>σ₁=1, σ₂=4; kernel 17×17.</p><p>Giảm thành phần tần số thấp. Tính trên số thực có dấu để giữ phần âm.</p></div><div><p class="label">ROBUST CONTRAST NORMALIZATION</p><div class="formula">Iout = 127,5 · [tanh(I₂ / τ) + 1]</div><p>Hai bước chuẩn hóa: α=0,1; τ=10; ε=10⁻⁸.</p><p>Nén giá trị cực trị; đầu ra uint8. Không thêm CLAHE vào pipeline mốc.</p></div></div>' + note('Biên bóng gắt và biên biểu cảm có thể cùng nằm trong dải tần còn lại. <b>Không coi DoG là phép tách bóng đổ hoàn hảo.</b>'),
    'src/preprocessing/dog_filter.py · contrast_equalization.py · PIPELINE_ARCHITECTURE.md §2.2')

lbp_example = '<div class="lbp-example"><div class="pixel-grid">' + ''.join(f'<span class="{"center-pixel" if i == 4 else ""}">{v}</span>' for i, v in enumerate([90,110,120,80,100,130,70,60,140])) + '</div><div><p class="label">VÍ DỤ MINH HỌA · KHÔNG PHẢI SỐ LIỆU ĐO</p><h3>Trung tâm = 100</h3><p>Đọc từ trên trái, theo chiều kim đồng hồ:</p><p class="bit-sequence">0 1 1 1 1 0 0 0</p><p>Bit p=0 bắt đầu ở trên trái → mã minh họa 30; có hai lần chuyển bit trên vòng tròn.</p></div></div>'
lbp = page('03 · SPATIAL UNIFORM LBP', 'So sánh lân cận thành mã;<br>giữ vị trí bằng 64 histogram',
    lbp_example + '<div class="three small-blocks">' + block('59', 'Uniform P8/R1', '58 mẫu có tối đa hai lần chuyển bit; các mẫu còn lại vào bin 59.') + block('8×8', 'Lưới không gian', 'Ảnh 128×128; mỗi ô 16×16 pixel. Ví dụ vuông 3×3 chỉ giải thích nguyên lý so sánh.') + block('L1', 'Vector 3.776 chiều', '64 × 59 bins; nối và chuẩn hóa L1. Lấy mẫu vòng tròn trong code dùng nội suy.') + '</div>' + note('<b>Không phải histogram LBP toàn ảnh.</b> Giữ vị trí giúp phân biệt vùng mắt, mày và miệng.'),
    'src/feature_extraction/lbp_descriptor.py · PIPELINE_ARCHITECTURE.md §2.3 · Ví dụ số được ghi rõ là minh họa')

metrics_page = page('04 · BASELINE VÀ CHỈ SỐ', 'Accuracy nhìn toàn bộ mẫu;<br>Macro F1 cho mỗi lớp một tiếng nói',
    '<div class="two modes"><div><p class="label">HOG–SVM / LBP–SVM</p><h3>Hai cách mô tả cùng ảnh mặt</h3><p>HOG: hướng gradient, ảnh xám thô.</p><p>LBP: kết cấu cục bộ sau Gamma–DoG–contrast.</p><p>Cùng SVM RBF: C=10, gamma=scale, class_weight=balanced.</p></div><div><p class="label">KHÔNG CHỈ ĐỌC MỘT CON SỐ</p><h3>Accuracy + Macro F1 + từng lớp</h3><p>Accuracy = tổng số đúng / tổng số ảnh.</p><p>F1 kết hợp precision và recall. Macro F1 là trung bình F1 của bảy lớp.</p><p>Lớp nhiều mẫu không được trọng số lớn hơn trong Macro F1.</p></div></div>' + note('Điểm SVM chưa hiệu chuẩn <b>không phải phần trăm tin cậy</b>. API không xuất confidence giả.'),
    'src/feature_extraction/hog_descriptor.py · svm_fer_classifier.py · Báo cáo đánh giá HOG / LBP')

f1 = page('04 · F1 TỪNG LỚP', 'Hai mô hình mạnh ở Vui vẻ;<br>Sợ hãi vẫn khó phân loại',
    '<div class="split chart-split"><div>' + bar_chart([(LABELS[i], [m['f1'][i] for m in DATA['full']]) for i in range(7)], MODELS, COLORS, height=520) + '</div><div>' + table(['Lớp', 'HOG F1', 'LBP F1'], [[LABELS[i], pct(DATA['full'][0]['f1'][i]), pct(DATA['full'][1]['f1'][i])] for i in range(7)]) + '</div></div>' + note('F1 là chỉ số theo lớp, <b>không phải xác suất của một ảnh</b>. Chênh lệch giữa lớp chưa chứng minh nguyên nhân là ánh sáng.'),
    'src/api/static/evidence/results.json · Hai lượt đánh giá toàn bộ 7.178 ảnh test')

confusion = page('04 · MA TRẬN NHẦM LẪN', 'Buồn bã, Bình thường và Sợ hãi<br>còn bị nhầm lẫn với nhau',
    '<div class="matrix-toolbar"><span>Nội dung ô:</span><button data-matrix-mode="count" aria-pressed="true">Số ảnh</button><button data-matrix-mode="rate" aria-pressed="false">Tỷ lệ trong hàng</button><span>Màu luôn chuẩn hóa theo hàng · Đường chéo là đúng</span></div><div class="two matrix-pair">' + ''.join(matrix_table(model, i) for i, model in enumerate(DATA['full'])) + '</div><p class="matrix-key">BT: Bình thường · VV: Vui vẻ · BB: Buồn bã · NN: Ngạc nhiên · GD: Giận dữ · GT: Ghê tởm · SH: Sợ hãi</p><div class="two matrix-reading"><p><b>HOG, hai cặp sai nhiều nhất:</b><br>' + top_confusions(DATA['full'][0]) + '</p><p><b>LBP, hai cặp sai nhiều nhất:</b><br>' + top_confusions(DATA['full'][1]) + '</p></div>',
    'src/api/static/evidence/results.json · Ma trận thật: hàng = ground truth, cột = prediction')

dim = page('04 · E4 · GIẢM SÁNG', 'LBP cao hơn HOG ở năm mức<br>giảm sáng dương đã thử',
    '<div class="split"><div>' + curves(DATA['e4']['dim'], True) + '<p class="micro blue-text">■ HOG–SVM &nbsp; <span class="purple-text">■ LBP–SVM</span></p></div><div class="stack">' + table(['Trần mean', 'HOG F1', 'LBP F1'], [[r[0].replace('Cap ', ''), pct(r[1]), pct(r[2])] for r in DATA['e4']['dim']]) + note('Cùng 350 ảnh, không fit lại. <b>Không quy pixel thành lux</b> hoặc suy ra chất lượng camera thật.') + '</div></div><p class="micro">Ảnh gốc là tham chiếu riêng, không nằm trên trục trần mức xám. Phép thử chưa mô phỏng nhiễu cảm biến.</p>',
    'experiments/results/20261125_201216_E4/metrics.csv · OBSERVATIONS.md · Model cố định')

mask = page('04 · E4 · CHE ĐEN', 'Che trái 25% làm LBP sụp giảm;<br>350/350 ảnh thành Buồn bã',
    '<div class="split"><div>' + curves(DATA['e4']['mask']) + '<p class="micro blue-text">■ HOG–SVM &nbsp; <span class="purple-text">■ LBP–SVM</span></p></div><div class="stack"><div class="large-number">4,24<span>% Macro F1</span></div><p>LBP khi che trái 25%; HOG còn <b>45,79%</b>.</p><p>Accuracy LBP <b>17,43%</b> bằng tỷ lệ 61 ảnh Buồn bã trong 350 ảnh, không cho thấy còn phân biệt được các lớp.</p>' + note('Khi ảnh đen hoàn toàn, cả hai model luôn dự đoán Giận dữ. Điểm khác 0 <b>không phải khả năng nhận diện còn lại</b>.') + '</div></div><p class="micro">Mask đen đồng thời xóa thông tin và tạo biên cứng; không mô tả nó như bóng đổ mềm.</p>',
    'E4 predictions_lbp_shadow_25.csv · OBSERVATIONS.md · metrics.csv · Không huấn luyện lại')

failures = page('04 · BA CA THẤT BẠI', 'Ảnh gốc đúng, ảnh suy giảm sai;<br>chưa thể quy lỗi cho riêng DoG',
    '<div class="split failure-detail"><div class="failure-large">' + img('src/api/static/evidence/failure-examples.png', 'Ba cặp ảnh E4 nguyên gốc: đúng ở ảnh gốc và sai ở ảnh bị suy giảm') + '</div><div class="stack">' + block('01', 'HOG · giảm sáng', 'Giận dữ → Sợ hãi; chi tiết trên mặt khó phân biệt hơn.') + block('02', 'HOG · che trái 50%', 'Ghê tởm → Buồn bã; một phần nội dung khuôn mặt bị xóa.') + block('03', 'LBP · che trái 25%', 'Sợ hãi → Buồn bã; phù hợp failure mode quan sát trong E4.') + note('Muốn tách nguyên nhân cần ablation trên chính điều kiện này. <b>Không kết luận cơ chế từ ba ảnh.</b>') + '</div></div>',
    'src/api/static/evidence/failure-examples.png · E4 failure_cases.json / OBSERVATIONS.md')

formulas = page('06 · PHỤ LỤC A · CÔNG THỨC', 'Các bước xử lý dùng trong code',
    '<div class="two appendix-formulas"><div><h3>Gamma và DoG</h3><div class="formula">Iγ = 255 · (I / 255)<sup>γ</sup></div><div class="formula">D = Gσ₁ * Iγ − Gσ₂ * Iγ</div><p>γ=0,2; σ₁=1; σ₂=4.<br>* là tích chập Gaussian; D giữ dấu.</p><h3>LBP</h3><div class="formula">Σ s(gp − gc) · 2<sup>p</sup></div><p>s(z)=1 nếu z≥0, ngược lại bằng 0.</p></div><div><h3>Robust contrast</h3><div class="formula">I₁ = D / max[(mean |D|<sup>α</sup>)<sup>1/α</sup>, ε]</div><div class="formula">I₂ = I₁ / max[(mean min(τ, |I₁|)<sup>α</sup>)<sup>1/α</sup>, ε]</div><div class="formula">Iout = 127,5 · [tanh(I₂ / τ) + 1]</div><p>α=0,1; τ=10; ε=10⁻⁸.<br>Chuyển về uint8 ở cuối bước contrast.</p></div></div>',
    'src/preprocessing/*.py · src/feature_extraction/lbp_descriptor.py · Công thức đối chiếu code hiện tại')

settings = page('06 · PHỤ LỤC B · CẤU HÌNH', 'Giữ rõ tập dữ liệu, model<br>và phạm vi của từng con số',
    table(['Phép đo', 'Dữ liệu', 'Thay đổi / giữ cố định'], [['Toàn test', '7.178 ảnh test', 'HOG / LBP mốc; cropped_faces; không fit lại'], ['E1', 'C1: 60 · C2: 2.836 · C3: 4.282', 'Dùng lại dự đoán test; tầng heuristic'], ['E2', '2.800 train / 700 validation', 'Seed 42; 9 cấu hình; fit SVM riêng'], ['E3', 'Cùng split E2', 'Full / no_DoG / raw LBP / global LBP'], ['E4', '350 ảnh test, phân tầng', 'Cùng ảnh mọi mức; hai model đóng băng']]) +
    '<div class="two"><p><b>Model mốc:</b> C=10, kernel RBF, gamma=scale, class_weight=balanced.</p><p><b>Reproducibility:</b> protocol, split, hash, CSV dự đoán và báo cáo nằm trong thư mục từng lượt chạy.</p></div>' + note('Thay kiểu đặc trưng phải dùng đúng artifact/version; <b>không đổi công thức inference với weights cũ.</b>'),
    'README.md · docs/PDF_ALIGNMENT_AND_IMPROVEMENT.md · E1–E4 protocol / summary / CSV')

faq = page('06 · PHỤ LỤC C · BẢO VỆ', 'Bốn câu hỏi cần trả lời thẳng',
    '<div class="two faq-grid">' + block('?', 'Vì sao chưa vượt HOG?', 'Dữ liệu test gốc và cấu hình hiện tại chưa ủng hộ ưu thế toàn pipeline. E3 cũng cho thấy raw LBP nhỉnh hơn full trên split nhỏ.') + block('?', 'Có phải model MLP không?', 'Không. Đặc trưng được trích thủ công bằng LBP/HOG, phân loại bởi SVM RBF.') + block('?', 'Camera có phải tracking 30 fps?', 'Không. Nhận diện định kỳ, tối đa bốn yêu cầu/giây, một yêu cầu đang chạy; tốc độ thực phụ thuộc máy.') + block('?', 'Có suy ra cảm xúc thật không?', 'Không. Nhãn chỉ mô tả biểu cảm được dự đoán trên ảnh; không phải kết luận tâm lý hay y tế.') + '</div>' + note('Với câu hỏi về độ bền ánh sáng thực: <b>chưa đủ bằng chứng</b>; cần dữ liệu và giao thức đánh giá phù hợp.'),
    'README.md · docs/PDF_ALIGNMENT_AND_IMPROVEMENT.md · E3 REPORT.md · E4 OBSERVATIONS.md')

references = page('06 · PHỤ LỤC D · NGUỒN', 'Tài liệu phương pháp<br>và bằng chứng trong repository',
    '<div class="split references"><div><h3>Ba tài liệu đã có trong đề cương</h3><ol><li><b>[1] Tan & Triggs, 2010.</b> Enhanced local texture feature sets for face recognition under difficult lighting conditions. IEEE TIP, 19(6), 1635–1650. DOI: 10.1109/TIP.2010.2042645.</li><li><b>[2] Ahonen, Hadid & Pietikainen, 2006.</b> Face description with local binary patterns: Application to face recognition. IEEE TPAMI, 28(12), 2037–2041. DOI: 10.1109/TPAMI.2006.244.</li><li><b>[3] Shan, Gong & McOwan, 2009.</b> Facial expression recognition based on Local Binary Patterns: A comprehensive study. Image and Vision Computing, 27(6), 803–816. DOI: 10.1016/j.imavis.2008.08.005.</li></ol></div><div class="stack"><h3>Nguồn có thể đối chiếu</h3><p><b>Mã nguồn:</b> pipeline, preprocessing, feature_extraction, training và API.</p><p><b>Dữ liệu trình bày:</b> results.json; summary/metrics/predictions của HOG, LBP và E1–E4 ngày 25/11/2026.</p><p><b>Ảnh:</b> FER2013 test, artifact ảnh trung gian E2, ca lỗi E4, ảnh chụp frontend thật.</p>' + note('Trích dẫn chép từ đề cương trong repo; <b>không truy cập internet để xác minh lại thư mục tham khảo</b>.') + '</div></div>',
    'DE_TAI_FACEID_EMOTION.md §V · PIPELINE_ARCHITECTURE.md · experiments/results/ · Không tải tài nguyên ngoài')

real_source = 'experiments/results/20261202_real_photos_frozen_v2/summary.json'
real = json.loads((ROOT / real_source).read_text(encoding='utf-8'))
rows = []
for condition, label in [('even_light', 'Sáng đều'), ('side_light', 'Sáng lệch bên'),
                         ('backlight', 'Ngược sáng'), (None, 'Toàn bộ')]:
    scores = [model['by_condition'][condition] if condition else model['overall']
              for model in (real['results']['hog'], real['results']['lbp'])]
    common = scores[0]
    rows.append([label, f"{common['detected_faces']}/{common['images']}",
                 *[pct(score[key]) for score in scores for key in ('accuracy', 'macro_f1')]])
coverage = '<div class="coverage">' + ''.join(
    f'<div><span>{label}</span><b>{row["detected_faces"]}/{row["images"]}</b>'
    f'<meter min="0" max="{row["images"]}" value="{row["detected_faces"]}" aria-label="{label}: ảnh có một khung mặt"></meter></div>'
    for label, row in [(name, real['results']['hog']['by_condition'][key]) for key, name in
                       [('even_light', 'Sáng đều'), ('side_light', 'Sáng lệch bên'), ('backlight', 'Ngược sáng')]]
) + '</div>'
real_photos = page('04 · KIỂM CHỨNG TRÊN ẢNH THỰC TẾ', 'Ngược sáng: Haar chỉ trả đúng một khung mặt ở 17/30 ảnh',
      '<p>Hai mô hình cố định dùng chung vùng mặt. Trong 90 ảnh của ba người, một ảnh trùng được tính một lần.</p>' + coverage +
      table(['Ánh sáng', 'Một khung / số ảnh', 'HOG Acc.', 'HOG F1', 'LBP Acc.', 'LBP F1'], rows) +
      note('Accuracy và Macro F1 (7 lớp) tính trên mọi ảnh của từng hàng, gồm cả 22 ca lỗi phát hiện trong toàn bộ tập. '
           'Trong 67 ảnh có một khung, HOG đoán sai 45 ảnh và LBP sai 40 ảnh.'), real_source)
model_choice = page('03 · LỰA CHỌN MÔ HÌNH', 'Vì sao so sánh HOG–SVM với LBP–SVM?',
    '<div class="two modes"><div><p class="label">HOG–SVM · MỐC SO SÁNH</p>'
    '<h3>Hướng của đường nét</h3><p>HOG thống kê hướng thay đổi mức xám theo vùng trên ảnh mặt. '
    'Đường cong của miệng hay độ nghiêng của lông mày có thể làm phân bố hướng thay đổi.</p>'
    '<p>Chọn HOG làm mốc để đo hiệu quả của đặc trưng đường nét trên ảnh xám gốc.</p></div>'
    '<div><p class="label">SPATIAL LBP–SVM · PHƯƠNG PHÁP KHẢO SÁT</p>'
    '<h3>Kết cấu quanh từng điểm ảnh</h3><p>Sau Gamma, DoG và chuẩn hóa tương phản, LBP so sánh mức xám '
    'với các điểm lân cận rồi đếm mẫu trong từng ô trên mặt.</p>'
    '<p>Chọn LBP để kiểm tra liệu các so sánh cục bộ còn giữ dấu hiệu biểu cảm khi độ sáng thay đổi.</p></div></div>'
    + note('Hai nhánh học trên cùng tập train, dùng SVM RBF với cùng quy tắc đặt tham số và được chấm trên cùng ảnh test. '
           'Chênh lệch đo cả tiền xử lý lẫn đặc trưng. E3 khảo sát riêng đóng góp của từng bước.'),
    'README.md · PIPELINE_ARCHITECTURE.md · Báo cáo đánh giá HOG và LBP trên FER2013')
slides = [original[0], original[1], original[2], original[3], original[4], protocol,
          original[5], original[6], gamma, dog, lbp, original[9], model_choice, metrics_page,
          original[11], f1, confusion, original[12], original[13], original[14],
          dim, mask, failures, real_photos, original[16], original[17], formulas, settings, faq, references]

KEYS = ['cover','problem','goals','dataset','eda','split','architecture','input','gamma','dog-contrast','lbp','svm','model-choice','metrics','overall','f1','confusion','e1','e2','e3','dim','mask','failures','real-photos','demo','conclusion','formulas','settings','faq','references']
old_targets = {4:'dataset',6:'architecture',8:'gamma',9:'lbp',12:'overall',13:'e1',16:'dim',17:'demo'}
slides[0]['content'] = re.sub(r'data-go="(\d+)"', lambda m: f'data-go="{old_targets[int(m[1])]}"', slides[0]['content'])
for key, slide_data in zip(KEYS, slides):
    slide_data['key'] = key

# Specific notes live beside each slide, are updated with it and never printed.
NOTES = {
 'real-photos': ('LBP có Accuracy cao hơn HOG ở cả ba điều kiện trong mẫu này.', 'Một khung Haar vẫn có thể khoanh sai vùng. Ba người và điều kiện sáng do người chụp ghi nhận chỉ cho phép mô tả mẫu đã đo.', 'Chuyển sang demo để theo dõi quá trình từ ảnh đầu vào đến dự đoán.'),
 'cover': ('Giới thiệu FER Lab và thách thức ánh sáng không đồng đều.', 'Phương pháp là thị giác truyền thống, không phải deep learning. Báo cáo cả kết quả không vượt baseline.', 'Bắt đầu từ lý do ánh sáng làm bài toán khó.'),
 'problem': ('Độ sáng không đều có thể làm đặc trưng đổi dù biểu cảm không đổi.', 'Tách ba vấn đề: thay mức xám, biên bóng gắt và mất thông tin. Mask đen không tương đương bóng mềm.', 'Mục tiêu nào dự án thực sự giải quyết?'),
 'goals': ('Một ảnh hợp lệ trả về một trong bảy nhãn biểu cảm.', 'Đọc theo thứ tự EMOTIONS của code. Nhãn là dự đoán biểu cảm, không suy ra trạng thái tâm lý.', 'Giới thiệu dữ liệu đã dùng thật.'),
 'dataset': ('FER2013 gồm 28.709 train và 7.178 test, ảnh gốc 48×48.', 'Pipeline resize lên 128×128 để xử lý thống nhất, không phục hồi độ phân giải thật.', 'Quan sát phân bố lớp trước khi đọc điểm số.'),
 'eda': ('Train và test đều mất cân bằng, lớp Ghê tởm có ít mẫu.', 'Chỉ vào thanh Train/Test của Vui vẻ và Ghê tởm. Ảnh mẫu không đại diện cho độ chính xác.', 'Giải thích vì sao cần giữ rõ các tập và Macro F1.'),
 'split': ('Validation dùng để khảo sát, test dùng đánh giá cuối.', 'E2/E3 dùng 3.500 ảnh từ train; E4 là 350 ảnh test riêng. Chưa xác minh tách danh tính.', 'Theo dõi ảnh đi qua hệ thống thế nào.'),
 'architecture': ('Train và inference gọi cùng logic chuẩn bị ảnh và trích đặc trưng.', 'Model lưu artifact kèm version đặc trưng. HOG bỏ nhánh xử lý ánh sáng của LBP.', 'Hai chế độ đầu vào phải được phân biệt.'),
 'input': ('Ảnh thường dùng Haar; cropped_faces dùng nguyên vùng ảnh.', 'Haar không phải đóng góp xử lý ánh sáng. Cropped không kiểm tra số mặt và không dùng cho toàn cảnh.', 'Đi vào chuỗi chuẩn hóa ánh sáng.'),
 'gamma': ('Gamma dưới 1 nâng các mức xám thấp.', 'Ảnh trên trang là artifact E2 thật. Model mốc dùng 0,2; 0,5 chỉ là ứng viên tốt trên validation đã đo.', 'Nâng sáng chưa xử lý hết nền và biên bóng.'),
 'dog-contrast': ('DoG và contrast thay đổi biểu diễn, không bảo đảm xóa bóng.', 'DoG phải giữ số âm. Contrast dùng chuẩn hóa hai lần và tanh; không thêm CLAHE.', 'Sau chuẩn hóa, mã hóa kết cấu bằng LBP.'),
 'lbp': ('LBP so sánh lân cận; lưới giữ vị trí vùng mặt.', 'Ví dụ 3×3 chỉ minh họa bit, không phải ảnh thực nghiệm. Code lấy mẫu vòng tròn P8/R1 có nội suy; 64×59=3.776.', 'Vector này đi vào SVM, không vào MLP.'),
 'model-choice': ('HOG mô tả hướng biên, Spatial LBP mô tả kết cấu cục bộ theo vị trí.', 'Hai SVM được huấn luyện riêng theo cùng quy tắc. Khi gamma=scale, gamma hiệu dụng phụ thuộc vào biểu diễn đặc trưng.', 'Tiếp theo là các chỉ số dùng để so sánh hai mô hình.'),
 'svm': ('Bộ phân loại là scikit-learn SVC kernel RBF.', 'C và gamma của SVM khác gamma xử lý ảnh. Điểm decision_function không phải xác suất.', 'Vì sao chọn hai cách biểu diễn khuôn mặt cho cùng bộ phân loại?'),
 'metrics': ('Accuracy và Macro F1 trả lời hai góc nhìn khác nhau.', 'Macro F1 tính mỗi lớp như nhau. HOG và LBP dùng cùng loại bộ phân loại nhưng cách trích đặc trưng khác.', 'Đọc kết quả toàn bộ test trước khi xét từng lớp.'),
 'overall': ('HOG đạt Accuracy 59,77% và Macro F1 59,85%; đều cao hơn LBP.', 'Cùng 7.178 ảnh, không lỗi xử lý trong hai lượt đo. Không khẳng định phương pháp đề xuất vượt baseline.', 'Nhìn vào F1 từng lớp để biết điểm yếu.'),
 'f1': ('Hai mô hình mạnh ở Vui vẻ, Sợ hãi có F1 thấp.', 'Hover hoặc focus một thanh để xem đúng giá trị. Số trên bảng là F1 lớp, không phải confidence của ảnh.', 'Ma trận cho biết những nhãn nào bị nhầm.'),
 'confusion': ('Hàng là nhãn thật; cột là dự đoán; đường chéo là đúng.', 'Màu chuẩn hóa trong từng hàng. Nút tỷ lệ chỉ đổi chữ trong ô, không đổi số liệu gốc hoặc cách tô màu. Các cặp sai lớn được tính từ ma trận.', 'Kiểm tra kết quả theo điều kiện mức xám bằng E1.'),
 'e1': ('HOG cao hơn ở cả ba tầng, nhưng C1 chỉ có 60 ảnh.', 'Tầng là heuristic theo độ lệch chuẩn và pixel tối, còn nhạy với tóc, nền và góc mặt.', 'Khảo sát tham số trên validation bằng E2.'),
 'e2': ('Gamma 0,5 tốt nhất trong chín cấu hình trên split này.', 'Accuracy 45,00%, Macro F1 37,74% là validation, không so trực tiếp với Accuracy test 57–60%. P16/R2 thay cả P và R.', 'Dùng E3 kiểm tra vai trò thành phần.'),
 'e3': ('Bỏ DoG giảm F1, nhưng bỏ cả chuẩn hóa lại nhích lên.', 'Ablation chưa chứng minh cơ chế riêng; gamma=scale của SVM cũng thay khi biểu diễn thay đổi. Chưa có kiểm định thống kê.', 'E4 đo khi tăng mức suy giảm, không fit lại.'),
 'dim': ('LBP cao hơn HOG ở năm cap dương trên 350 ảnh đã chọn.', 'Ảnh gốc là tham chiếu ngoài trục. Không quy cap mean pixel sang lux hoặc suy ra cảm biến camera.', 'Giảm sáng và che khuất có thể cho kết quả rất khác.'),
 'mask': ('Mask trái 25% làm mọi dự đoán LBP thành Buồn bã.', 'Accuracy 17,43% chỉ là tỷ lệ lớp sadness trong tập con. Ảnh đen hoàn toàn khiến cả hai model luôn dự đoán anger.', 'Xem ba ca cụ thể mà không suy đoán quá mức về nguyên nhân.'),
 'failures': ('Ba ví dụ đều chuyển từ đúng trên ảnh gốc sang sai khi suy giảm.', 'Ảnh phóng lớn có thể mở bằng click hoặc Enter. Chưa thể khẳng định lỗi riêng DoG, contrast hay histogram từ các ca này.', 'Sau các biến đổi tổng hợp của E4, hãy xem hai mô hình xử lý ảnh chụp thật thế nào.'),
 'demo': ('Bốn tab tách rõ nhận diện ảnh, camera, dữ liệu và đánh giá.', 'Ảnh chụp là giao diện thật. Trình chiếu offline chỉ minh họa; demo trực tiếp cần backend localhost. Không hứa tracking 30 fps.', 'Kết luận dựa trên mức bằng chứng đang có.'),
 'conclusion': ('Hệ thống chạy được; giả thuyết độ bền ánh sáng thực còn cần kiểm chứng.', 'Tóm tắt đóng góp triển khai và thái độ báo cáo trung thực. Không biến kết quả giảm sáng thành kết luận tổng quát về bóng đổ.', 'Phần chính kết thúc. Dùng mục lục O để mở phụ lục theo câu hỏi.'),
 'formulas': ('Các công thức đối chiếu trực tiếp với code.', 'Gamma ảnh và gamma SVM là hai tham số khác nhau. DoG giữ dấu; epsilon ngăn chia 0, chỉ chuyển uint8 sau contrast.', 'Mở phụ lục cấu hình nếu cần hỏi về tái lập.'),
 'settings': ('Mỗi phép đo có tập dữ liệu và mục đích riêng.', 'Không nạp artifact khác version đặc trưng. Thư mục kết quả chứa protocol, split, dự đoán, hash và báo cáo.', 'Mở FAQ để trả lời ngắn các câu hỏi bảo vệ.'),
 'faq': ('Trả lời giới hạn thẳng, không né kết quả thấp hơn baseline.', 'Camera gọi định kỳ tối đa 4 yêu cầu/giây; thực tế bị chặn bởi thời gian xử lý. Không chẩn đoán tâm lý từ nhãn.', 'Tra nguồn nếu cần kiểm chứng số liệu.'),
 'references': ('Phân biệt tài liệu phương pháp với artifact thực nghiệm của nhóm.', 'Ba công trình lấy từ đề cương có sẵn; chưa truy cập internet để xác minh lại. Mọi hình và số liệu có nguồn cục bộ.', 'Kết thúc hoặc quay lại trang kết luận qua mục lục.'),
}

assert len(slides) == 30 and set(NOTES) == set(KEYS)

# Synchronize the maintained deck with the report and its additional evaluations.
title = 'Nhận diện biểu cảm khuôn mặt trong nhiều điều kiện ánh sáng'
members = [
    ('075206015931', 'Tống Minh Quân'),
    ('049206010752', 'Ngô Văn Tuấn'),
    ('075206008044', 'Trần Hoàng Thông'),
    ('089206002261', 'Thái Đăng Khôi'),
    ('077206003281', 'Phạm Văn Tiền'),
]
slides[0]['content'] = (
    '<div class="cover-grid"><div><p class="course">Xử lý ảnh và Thị giác máy tính · UTH</p>'
    '<h1>Nhận diện<br>biểu cảm<br><span>khuôn mặt.</span></h1>'
    '<p class="cover-lede">Trong nhiều điều kiện ánh sáng</p>'
    '<p class="micro">FER2013 · HOG–SVM · Spatial LBP–SVM</p></div>'
    '<div class="team"><h3>GVHD · TS. Võ Thượng Anh</h3><p class="label">SINH VIÊN THỰC HIỆN</p>'
    + ''.join(f'<p><span>{student}</span><b>{name}</b></p>' for student, name in members)
    + '<p class="micro">TP. Hồ Chí Minh · 03/12/2026</p></div></div>'
)
slides[0]['source'] = 'Báo cáo FER Lab · ' + REPORT_PDF
slides[KEYS.index('split')]['title'] = 'Validation để chọn tham số;<br>test đã dùng cho đánh giá bổ sung'
NOTES['cover'] = (title, 'GVHD là TS. Võ Thượng Anh. Giới thiệu năm thành viên trước khi vào bài toán.', 'Bắt đầu từ ảnh chụp ở ba điều kiện sáng.')
NOTES['split'] = ('Các lượt đo có phạm vi và mục đích riêng.', 'E6 dùng lại 1.000 ảnh từ tập test đã được quan sát. Lượt này khảo sát độ nhạy của hai mô hình cố định.', 'Theo dõi hai đường chuẩn bị ảnh.')

e6_dir = ROOT / 'experiments/results/20261202_E6_subset1000'
with (e6_dir / 'metrics.csv').open(encoding='utf-8-sig') as stream:
    e6_rows = list(csv.DictReader(stream))
lookup = {(r['model'], r['condition']): r for r in e6_rows}
e6_table = []
for condition, label in [('original', 'Ảnh gốc'), ('uniform_dim', 'Giảm sáng × 0,5'),
                         ('soft_side_light', 'Sáng bên'), ('backlight_proxy', 'Ngược sáng mô phỏng')]:
    values = [lookup[model, condition] for model in ('hog', 'lbp')]
    e6_table.append([label, *[pct(float(r['macro_f1'])) for r in values],
                     *[f"{float(r['delta_macro_f1_pp']):+.2f}".replace('.', ',') for r in values]])
e6 = page('04 · E6 · ÁNH SÁNG TỔNG HỢP', 'HOG dẫn đầu khi sáng bên;<br>LBP giữ điểm tốt hơn ở phép ngược sáng',
    '<p>Cùng 1.000 ảnh test phân tầng, seed 42; 8.000 dự đoán, hai mô hình cố định.</p>'
    + table(['Điều kiện', 'HOG F1', 'LBP F1', 'Δ HOG (điểm %)', 'Δ LBP (điểm %)'], e6_table)
    + note('Sáng bên nhân cường độ với hệ số tăng từ 0,25 đến 1. Ngược sáng mô phỏng làm tối vùng giữa ảnh và cộng mức nền 20.')
    + '<p class="micro">Chênh lệch so với ảnh gốc của cùng mô hình. Mẫu có 15 ảnh Ghê tởm. Phép biến đổi mức xám cần được kiểm chứng thêm trên ảnh chụp.</p>',
    'experiments/results/20261202_E6_subset1000/metrics.csv · protocol.json')
reviewed_dir = 'experiments/results/20261203_real_photos_reviewed_roi'
with (ROOT / reviewed_dir / 'reviewed_predictions.csv').open(encoding='utf-8-sig') as stream:
    reviewed = list(csv.DictReader(stream))
from sklearn.metrics import f1_score
roi_table = []
for kind in ('lbp', 'hog'):
    for mode, label in [('haar', 'Haar'), ('reviewed', 'Khung theo quan sát')]:
        truth = [r['true_label'] for r in reviewed]
        predicted = [r[f'{mode}_{kind}'] for r in reviewed]
        correct = sum(a == b for a, b in zip(truth, predicted))
        score = f1_score(truth, predicted, labels=DATA['classes'], average='macro', zero_division=0)
        roi_table.append([kind.upper(), label, f'{correct}/89', pct(correct/89), pct(score)])
roi = page('04 · VÙNG CẮT VÀ PHÂN LOẠI', 'Có đủ khuôn mặt trong đầu vào<br>chưa bảo đảm phân loại tốt hơn',
    table(['Mô hình', 'Cách lấy vùng mặt', 'Ảnh đúng', 'Accuracy', 'Macro F1'], roi_table)
    + '<div class="two"><p>Trong 22 ảnh Haar từ chối, mỗi mô hình đoán đúng thêm 4 ảnh khi có khung theo quan sát.</p>'
    '<p>Trên 67 ảnh còn lại, LBP giảm từ 27 xuống 17 ảnh đúng; HOG giảm từ 22 xuống 21.</p></div>'
    + note('Khung được cố định trước khi chạy mô hình và rà trực quan trên đủ 89 ảnh. Một lượt đánh dấu, chưa có người thứ hai đối chiếu. Thu vùng chữ nhật về ảnh vuông cũng thay đổi hình dạng.'),
    f'{reviewed_dir}/reviewed_boxes.csv · reviewed_predictions.csv')
for key, content, anchor in [('e6', e6, 'real-photos'), ('reviewed-roi', roi, 'demo')]:
    index = KEYS.index(anchor)
    content['key'] = key
    KEYS.insert(index, key)
    slides.insert(index, content)
NOTES['e6'] = ('Đọc cả điểm đạt được và độ thay đổi so với ảnh gốc.', 'HOG vẫn cao hơn ở sáng bên dù giảm nhiều hơn LBP. LBP dẫn đầu ở ngược sáng mô phỏng. Các biến đổi giữ nguyên ảnh và mô hình.', 'So sánh với bộ ảnh chụp thật.')
NOTES['reviewed-roi'] = ('HOG tăng Accuracy nhưng Macro F1 giảm sau khi đổi khung.', 'LBP đúng 21 ảnh, HOG đúng 25 ảnh. Cách cắt và biến dạng khi resize có thể ảnh hưởng đặc trưng. Khung mới cần đối chiếu độc lập.', 'Chuyển sang ứng dụng minh họa.')
slides[KEYS.index('conclusion')]['title'] = 'Hiệu năng phụ thuộc ánh sáng<br>và cách lấy vùng mặt'
slides[KEYS.index('conclusion')]['content'] = (
    '<div class="three conclusion"><div><p class="label">FER2013</p><h3>HOG dẫn đầu trên test gốc</h3>'
    '<p>Macro F1 59,85% với HOG, 56,96% với LBP trên 7.178 ảnh.</p></div>'
    '<div><p class="label">BIẾN ĐỔI ÁNH SÁNG</p><h3>Lợi thế thay đổi theo phép thử</h3>'
    '<p>E6 ngược sáng mô phỏng làm HOG giảm 7,67 điểm F1 và LBP giảm 0,61 điểm. E4 che trái 25% khiến LBP dự đoán cùng một lớp.</p></div>'
    '<div><p class="label">ẢNH CHỤP</p><h3>Vùng cắt cũng ảnh hưởng kết quả</h3>'
    '<p>Khung theo quan sát đưa đủ 89 ảnh đến bộ phân loại, nhưng Macro F1 của cả hai giảm. Cần đối chiếu khung độc lập và tăng số người.</p></div></div>'
    '<div class="closing"><b>Dự đoán biểu cảm trên ảnh cần được diễn giải trong phạm vi dữ liệu đã đo.</b></div>'
)
NOTES['conclusion'] = ('Tổng hợp test gốc, biến đổi tổng hợp và ảnh chụp.', 'Kết quả phụ thuộc phép biến đổi và cách cắt. Hai mô hình chưa cho thấy ưu thế nhất quán trên các điều kiện.', 'Mở phụ lục khi cần công thức hoặc giao thức.')
slides[KEYS.index('settings')]['content'] += '<p class="micro">E6 · 1.000 ảnh test, bốn điều kiện · Khung theo quan sát · Cùng 89 ảnh chụp, hai mô hình cố định.</p>'
slides[KEYS.index('problem')]['content'] = slides[KEYS.index('problem')]['content'].replace('ở trang 24', f"ở trang {KEYS.index('real-photos')+1}")
for slide_data in slides:
    slide_data['source'] = slide_data['source'].replace(
        'docs/PDF_ALIGNMENT_AND_IMPROVEMENT.md §2', 'src/emotion_recognition/svm_fer_classifier.py'
    ).replace(
        'docs/PDF_ALIGNMENT_AND_IMPROVEMENT.md', 'docs/main.pdf'
    ).replace(
        'PIPELINE_ARCHITECTURE.md §2.2', 'src/pipeline.py'
    ).replace(
        'PIPELINE_ARCHITECTURE.md §2.3', 'src/feature_extraction/lbp_descriptor.py'
    ).replace(
        'PIPELINE_ARCHITECTURE.md', 'src/pipeline.py'
    )
slides[KEYS.index('conclusion')]['source'] = (
    'docs/main.pdf · experiments/results/20261202_E6_subset1000/metrics.csv · '
    f'{reviewed_dir}/reviewed_predictions.csv'
)
slides[KEYS.index('lbp')]['source'] = 'src/feature_extraction/lbp_descriptor.py · Ví dụ số minh họa nguyên lý'
slides[KEYS.index('svm')]['source'] = 'src/emotion_recognition/svm_fer_classifier.py · src/training/train.py'
slides[KEYS.index('dog-contrast')]['source'] = (
    'src/preprocessing/dog_filter.py · src/preprocessing/contrast_equalization.py · src/pipeline.py'
)
slides[KEYS.index('references')]['content'] = (
    '<div class="split references"><div><h3>Tài liệu phương pháp</h3><ol>'
    '<li><b>[1] Tan &amp; Triggs, 2010.</b> Enhanced local texture feature sets for face recognition under difficult lighting conditions. IEEE TIP, 19(6), 1635–1650. DOI: 10.1109/TIP.2010.2042645.</li>'
    '<li><b>[2] Ahonen, Hadid &amp; Pietikainen, 2006.</b> Face description with local binary patterns: Application to face recognition. IEEE TPAMI, 28(12), 2037–2041. DOI: 10.1109/TPAMI.2006.244.</li>'
    '<li><b>[3] Shan, Gong &amp; McOwan, 2009.</b> Facial expression recognition based on Local Binary Patterns: A comprehensive study. Image and Vision Computing, 27(6), 803–816. DOI: 10.1016/j.imavis.2008.08.005.</li>'
    '</ol></div><div class="stack"><h3>Mã nguồn và báo cáo</h3>'
    '<p><a href="https://github.com/t-minhquan/Computor-Vision_FinalLab" target="_blank" rel="noopener noreferrer">github.com/t-minhquan/<br>Computor-Vision_FinalLab</a></p>'
    '<p><a href="main.pdf" target="_blank" rel="noopener">Báo cáo đầy đủ · docs/main.pdf</a></p>'
    '<p><b>FER2013 và E1–E4:</b> tệp summary, metrics và dự đoán trong experiments/results/.</p>'
    '<p><b>E6:</b> experiments/results/20261202_E6_subset1000/.</p>'
    '<p><b>Ảnh chụp:</b> 20261202_real_photos_frozen_v2/ và 20261203_real_photos_reviewed_roi/ trong experiments/results/.</p>'
    '</div></div>'
)
slides[KEYS.index('references')]['source'] = (
    'docs/main.pdf · src/pipeline.py · experiments/results/'
)
slides[KEYS.index('dataset')]['source'] = FER2013_URL + ' · 28.709 train / 7.178 test · 48×48 pixel'
slides[KEYS.index('dataset')]['content'] += (
    '<p class="micro">Nguồn dữ liệu: <a href="' + FER2013_URL
    + '" target="_blank" rel="noopener noreferrer">FER2013 · msambare / Kaggle</a></p>'
)
references_slide = slides[KEYS.index('references')]
references_slide['content'] = references_slide['content'].replace(
    '<p><b>FER2013 và E1–E4:</b>',
    '<p><b>Dữ liệu:</b> <a href="' + FER2013_URL + '" target="_blank" rel="noopener noreferrer">FER2013 · msambare / Kaggle</a>.</p><p><b>E1–E4:</b>'
).replace(
    'href="main.pdf"', 'href="' + esc(REPORT_PDF) + '"'
).replace('Báo cáo đầy đủ · docs/main.pdf', 'Báo cáo đầy đủ của nhóm')
for slide_data in slides:
    slide_data['source'] = slide_data['source'].replace('docs/main.pdf', 'Báo cáo PDF trong docs/')
NOTES['references'] = (
    'Các đường dẫn thực nghiệm tính từ thư mục gốc của kho mã nguồn.',
    'Báo cáo PDF và kho GitHub có liên kết để mở. Các số liệu và ảnh cần cho trình chiếu đã nhúng trong HTML.',
    'Quay lại kết luận qua mục lục khi cần.'
)
assert len(slides) == 32 and set(NOTES) == set(KEYS)

CSS = (ROOT / 'scripts/viewport-base.css').read_text(encoding='utf-8') + '\n' + (ROOT / 'scripts/fer_slides.css').read_text(encoding='utf-8')
JS = (ROOT / 'scripts/fer_slides.js').read_text(encoding='utf-8')
FAMILY = {1:(BLUE,'#e1e7fc'),2:(BLUE,'#e1e7fc'),3:(PURPLE,'#ece6fd'),4:(ORANGE,'#fde6d6'),5:(GREEN,'#dcf2e1'),6:('#111','#ececec')}
sections = [('problem','Bài toán'),('dataset','Dữ liệu'),('architecture','Phương pháp'),('metrics','Thực nghiệm'),('demo','Demo')]
positions = {key:i+1 for i,key in enumerate(KEYS)}

# The overall page now summarizes aggregate metrics; class detail has its own page.
slides[KEYS.index('overall')]['content'] = '<div class="split overall-summary"><div class="stack"><div class="large-number">7.178 <span>ảnh test</span></div>' + comparison + '<p class="micro">Cùng ảnh đã cắt mặt, hai model cố định, không lỗi xử lý trong hai lượt đánh giá.</p></div><div class="stack">' + block('H', 'HOG–SVM: 59,77% Accuracy', 'Macro F1 59,85%; ảnh xám thô, đặc trưng hướng gradient.') + block('L', 'LBP–SVM: 57,84% Accuracy', 'Macro F1 56,96%; Gamma–DoG–contrast–Spatial LBP.') + note('Trên test gốc, <b>HOG cao hơn ở cả hai chỉ số</b>. Không kết luận pipeline đề xuất tốt hơn baseline.') + '</div></div>'

parts=[]
for i,s in enumerate(slides,1):
    key=s['key']
    group=int(s['group'][:2]) if s['group'][:2].isdigit() else 1
    color,tint=FAMILY[group]
    title_text=s['title'].replace('<br>',' ') or 'FER Lab · Nhận diện biểu cảm khuôn mặt'
    title_text=re.sub('<[^>]+>','',title_text)
    nav='<nav class="strip" aria-label="Phần trình bày">'+''.join(f'<button data-go="{target}" class="{"current" if j==group else ""}">{name}</button>' for j,(target,name) in enumerate(sections,1))+'</nav>'
    header='' if i==1 else f'<header class="top"><span class="tag">{s["group"]}</span>{nav}<span class="page">{i:02}</span></header>'
    heading=f'<h2 tabindex="-1" id="title-{i}">{s["title"]}</h2>' if s['title'] else ''
    content=s['content'].replace('<h1>','<h1 tabindex="-1">')
    if i==1:
        content=re.sub(r'(data-go="([a-z-]+)"[^>]*><small>)\d+(</small>)',lambda m:f'{m[1]}{positions[m[2]]:02}{m[3]}',content)
    # Add a consistent zoom affordance to actual figures and SVG charts.
    content=re.sub(r'<img class="([^"]*)"',lambda m:f'<img data-zoom="{esc(title_text)}" class="{m[1]}"' if m[1]=='demo-shot' else m[0],content)
    content=content.replace('class="chart" role="img"',f'class="chart" data-zoom="{esc(title_text)}" role="img"')
    if key in ['gamma','failures']:
        content=content.replace('<img class=""',f'<img data-zoom="{esc(title_text)}" class=""')
    if 'data-zoom=' in content:
        content+='<p class="zoom-hint">Chọn hình hoặc nhấn Enter để phóng to</p>'
    notes=''.join(f'<h3>{label}</h3><p>{esc(text)}</p>' for label,text in zip(['Thông điệp','Giải thích khi nói','Chuyển ý'],NOTES[key]))
    parts.append(f'<section id="slide-{i}" data-key="{key}" data-title="{esc(title_text)}" class="slide {s["extra"]}{" active" if i==1 else ""}" style="--family:{color};--tint:{tint}" aria-labelledby="title-{i}" aria-hidden="{"false" if i==1 else "true"}" {"" if i==1 else "inert"}>{header}<div class="slide-content">{heading}<div class="body">{content}</div></div><aside class="speaker-notes">{notes}</aside><footer class="source"><b>Nguồn</b><code>{esc(s["source"])}</code></footer></section>')

parts[0]=parts[0].replace('<h1 tabindex="-1">','<h1 tabindex="-1" id="title-1">')
controls='''<div class="controls" role="group" aria-label="Điều khiển trình chiếu"><button id="previous" aria-label="Trang trước">←</button><select id="slide-picker" aria-label="Chọn trang"></select><span id="position"></span><button id="next" aria-label="Trang sau">→</button><button id="overview" title="Mục lục (O)">Mục lục</button><button id="notes-toggle" aria-expanded="false" aria-controls="notes-panel" title="Ghi chú người nói (N)">Ghi chú</button><button id="fullscreen" aria-pressed="false" title="Toàn màn hình (F)">Toàn màn hình</button><button id="print">In / PDF</button><span class="key-hint">← → · O · N · F</span></div><div class="progress" id="progress" aria-hidden="true"></div><p class="sr-only" id="announcement" role="status"></p><aside id="notes-panel" class="notes-panel" aria-label="Ghi chú người nói" hidden><h2 id="notes-title"></h2><div id="notes-content"></div><p class="notes-help">N: bật/tắt ghi chú · O: mục lục · ← →: chuyển trang · Escape: đóng ghi chú. Ghi chú không được in.</p></aside><dialog id="slide-dialog" aria-labelledby="dialog-title"><header class="dialog-head"><h2 id="dialog-title"></h2><button id="dialog-close" aria-label="Đóng hộp thoại">Đóng · Esc</button></header><div id="dialog-content"></div></dialog><p id="chart-tooltip" class="chart-tooltip" role="status" hidden></p>'''
snapshot=json.dumps(DATA,ensure_ascii=False).replace('</','<\\/')
document='<!DOCTYPE html>\n<html lang="vi"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light"><meta name="description" content="FER Lab: 28 trang báo cáo và 4 phụ lục, dữ liệu thực nghiệm cục bộ."><title>'+title+'</title><style>\n'+CSS+'\n</style></head><body><main class="deck" aria-label="Báo cáo dự án FER Lab">\n'+'\n'.join(parts)+'\n</main>'+controls+'<script type="application/json" id="evidence-snapshot">'+snapshot+'</script><script>\n'+JS+'\n</script></body></html>'

def main():
    import argparse
    parser=argparse.ArgumentParser(description='Build 28 main FER slides and 4 appendices, fully offline.')
    parser.add_argument('--output',type=Path,default=ROOT/'docs/fer_lab_slides.html')
    parser.add_argument('--replace',action='store_true',help='Explicitly allow replacing the requested output file.')
    args=parser.parse_args()
    if args.output.exists() and not args.replace:
        parser.error('Output exists; use --replace to rebuild it.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(document,encoding='utf-8')
    print(f'Built {args.output}: {len(slides)} slides, {len(document.encode("utf-8")):,} bytes; all assets embedded.')

if __name__=='__main__':
    main()
