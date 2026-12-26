# capenergy-lab — Điện dung từ cực tiểu năng lượng tĩnh điện: census exact

Mô phỏng exact (Fraction, thư viện chuẩn thuần) cơ chế trong
*Machine learning for analog IC design: a label-free neural operator
trained on electrostatic energy* (Chengcheng Qian, Gang Wang, Lutianze Xu,
Xue Feng; arXiv:2612.41230, nộp 24/12/2026). Lab chỉ đọc abstract của bài
báo: **không** tái lập neural operator, benchmark CapBench (SkyWater
130 nm, NanGate 45 nm), hay các số liệu của tác giả (sai số điện dung tổng
~0,9% so 1,75–3,86% của mô hình có nhãn; readout trên layout thật cao hơn
FEM cùng lưới 1,3%; lệch tỉ số tụ MSB 0,34% → 0,08%). Mọi định nghĩa dưới
đây là hình thức hoá của lab; số liệu là của lab.

## Hình thức hoá

- Lưới Laplace rời rạc: nút mang thế `u`, cạnh `e=(i,j)` có độ dẫn hữu tỉ
  `eps_e > 0` (hằng số điện môi × hệ số hình học). Năng lượng tĩnh điện
  `E(u) = Σ eps_e (u_i − u_j)²`; với thế điện cực cố định (Dirichlet) và
  hiệu thế đơn vị, điện dung là `C = min E = E(u*)`, `u*` điều hoà rời rạc.
  Giải exact bằng khử Gauss thưa chọn pivot bậc tối thiểu (Fraction), lưới
  tinh luyện tới 25×49 nút vẫn exact.
- Ba cách đọc điện dung từ một thế xấp xỉ: **đọc năng lượng** `E(u)`,
  **đọc điện tích** `Q+(u)` (thông lượng qua điện cực dương), và **cận
  đối ngẫu Thomson** `1/Σ f_e²/eps_e` cho mọi thông lượng đơn vị `f`.
- Xấp xỉ kiểu neural operator: cực tiểu hoá năng lượng trong không gian
  con Ritz (basis đa thức bong bóng toàn cục so basis mũ tent cục bộ),
  điều kiện biên mềm bằng phạt `λ`, huấn luyện gradient descent exact trên
  hệ số, và toán tử khấu hao (hệ số tối ưu trung bình trên layout huấn
  luyện, áp nguyên vẹn cho layout kiểm tra).
- Gradient bố cục `dC/deps_e = (u_i − u_j)²` (định lý bao), ma trận điện
  dung Maxwell nhiều cực, màn chắn nối đất/thả nổi, trường rìa (fringing),
  bão hoà tương phản vật liệu, cận Wiener, và khớp tỉ số cặp tụ bằng hai
  núm chỉnh điện môi.

## Phát hiện chính (benchmark 10 bảng, ~9 giây)

- **Đọc năng lượng bậc hai, đọc điện tích bậc nhất — nhưng hệ số quyết
  định điểm giao.** `E(u*+tδ) − C = t²E(δ)` exact, còn sai số điện tích
  đúng tuyến tính theo `t` và có thể âm (đánh giá thấp 4–5/12 layout).
  Với nhiễu thô, tại `t=0,1` đọc năng lượng sai 62,5% so điện tích 16,7%;
  tại `t=0,01` năng lượng thắng 0,63% so 1,67%. Nhiễu mịn điểm giao sớm
  hơn (4,87% so 3,70% tại `t=0,1`). Sai số nội thất triệt tiêu gần điện
  cực thì điện tích đọc *exact* dù năng lượng còn sai — hai readout nhìn
  hai vùng lỗi khác nhau.
- **Cặp cận nguyên–đối ngẫu kẹp được sai số không cần nhãn:** thế thử
  ramp cho cận trên +9,8–13,1%, thông lượng đều cho cận dưới −12,6–18,3%,
  thông lượng tối ưu cộng một dòng vòng 1/20 vẫn cho cận dưới chỉ thấp
  hơn `C` ~0,2%. Một mô hình không nhãn vẫn tự chứng nhận được khoảng
  chứa đáp án nếu nó xuất cả thế lẫn thông lượng.
- **Basis toàn cục tự làm khó huấn luyện:** đa thức bậc 3 (dim 10) đạt sai
  số Ritz 4,53% nhưng `κ(H)=1930`, GD 60 bước còn dư năng lượng 3,55% của
  `C`; basis mũ tent (dim 15, sai số 5,69%) có `κ=22,7` và GD chạm dư
  ≤0,9% trong 3 bước. Chọn biểu diễn là chọn tiền điều kiện.
- **Điều kiện biên mềm làm readout thấp có hệ thống:** phạt `λ` cho
  `E/C = 0,81` tại `λ=4`, `0,986` tại `λ=64`, `0,99913` tại `λ=1024` —
  sai số giảm như `1/λ`, và đọc điện tích luôn gần hơn đọc năng lượng
  khoảng một nửa sai số. Ép biên cứng (Ritz) thì ngược lại: luôn đánh giá
  cao, đơn điệu giảm theo basis lồng nhau.
- **Gradient bố cục tập trung và lõm:** 10% cạnh giữ 42,8% tổng độ nhạy,
  25% cạnh giữ 75,5% (8 layout ngẫu nhiên). Tăng điện môi một mảng ×4,
  dự báo tuyến tính của gradient vượt exact gần gấp đôi (+22–25% dự báo
  so +8,7–11,9% exact) vì `C(eps)` lõm — bước chỉnh bố cục theo gradient
  phải giảm chấn, không đi hết bước tuyến tính.
- **Màn chắn nối đất "tăng" điện dung đo được:** kéo dài đoạn chắn giữa
  hai cực làm hạng tử tương hỗ `−M02` sụp 0,323 → 0 (chắn kín), nhưng
  readout điện tích khi chắn nối đất *tăng* 1,66 → 2,00 vì điện tích chảy
  vào màn chắn; chắn thả nổi chỉ nhích `C` 0,9304 → 0,9339. Tổng hàng ma
  trận Maxwell đúng 0 trong mạng kín. Chắn tốt cho nhiễu xuyên âm, tệ cho
  tải — hai con số phải đọc cùng nhau.
- **Trường rìa và lưới:** mở biên miền từ 0 → 6 ô làm `C` tăng 2,25 →
  3,10 (+38% trên công thức bản cực lý tưởng, vẫn đang tăng). Tinh luyện
  lưới `k=1→4` cho `C` 4,430 → 4,098 với bước thay đổi −0,227/−0,071/
  −0,035 — hội tụ chậm kiểu `1/k` do kỳ dị góc điện cực, nên so sánh
  "cùng lưới" (như abstract) và so với giới hạn liên tục là hai chuyện
  khác nhau.
- **Tương phản vật liệu bão hoà:** điện môi vùng chứa 1/16 → 256 chỉ đưa
  `C` 0,890 → 1,495; 16× cuối (64→256) mua thêm 0,013 so 0,120 của 16×
  trước. Cận Wiener (trung bình điều hoà–số học) giữ 10/10 layout ngẫu
  nhiên, `C` nằm trung bình ở 40,8% khoảng.
- **Khớp tỉ số tụ bằng gradient chạy được trong một bước:** lệch tỉ số
  1,370% do điện môi nửa trên cao 5%; giải tuyến tính hoá hai núm chỉnh
  (giữ tổng không đổi) cho −2,70%/+2,18%, giải exact lại còn lệch
  −0,004% và tổng đổi −0,010% — phi tuyến còn lại nhỏ hơn lệch ban đầu
  hơn 300 lần.
- **Khấu hao hoá gãy theo tương phản, không theo vị trí:** hệ số trung
  bình trên 4 vị trí vùng chứa áp cho vị trí mới sai 6,90% (so Ritz từng
  layout 5,69%), nhưng tương phản `eps=16/64` ngoài phân phối huấn luyện
  làm sai số vọt 69%/350% — và ngay Ritz từng layout cũng sai 28%/66% vì
  basis mũ không biểu diễn được trường quanh vùng tương phản cao. Giới
  hạn nằm ở biểu diễn trước khi nằm ở khấu hao.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test
python3 -m benchmarks.bench             # 10 bảng exact
```

## English summary

Exact rational-arithmetic lab (pure standard library) for capacitance as
the minimum of electrostatic energy on a discrete Laplace grid, motivated
by the label-free neural-operator paper arXiv:2612.41230 (abstract only;
no CapBench reproduction). Findings: energy readout error is exactly
quadratic in the potential error while charge readout is exactly linear
and sign-indefinite, with a roughness-dependent crossover; primal trial
potentials and Thomson dual fluxes sandwich C label-free; global
polynomial Ritz bases are ~85x worse conditioned than local hat bases,
which dominates gradient-descent training; soft (penalty) boundary
conditions bias the readout low like 1/lambda while hard Ritz biases it
high; layout sensitivities concentrate (top 10% of edges hold 42.8%) and
C(eps) is concave so gradient steps overshoot ~2x; a grounded shield
suppresses mutual capacitance to zero yet raises the charge readout;
fringing adds +38% over the ideal plate formula and mesh refinement
converges like 1/k; material contrast saturates; one linearised
two-knob gradient step cuts capacitor ratio deviation from 1.370% to
0.004%; amortised coefficients generalise across inclusion positions but
break under contrast shift, where the basis itself is the bottleneck.
