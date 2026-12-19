# Báo cáo Tổng hợp Kết quả Thực nghiệm & Bản đồ Số liệu Bài báo ICIIT (ACM / Scopus)

**Đề tài:** *DeCo-PatchTST: Lightweight Decoupled Gossip and Continual Consolidation for Week-Ahead Residential Load Forecasting*  
*(Đã đồng bộ 100% với bản thảo LaTeX `paper_draft/main.tex` và toàn bộ kết quả chạy bổ sung `03a` + `03b`)*

---

## PHẦN 1: TÓM TẮT ĐIỀU HÀNH BÁO CÁO TIẾN ĐỘ CHO GIẢNG VIÊN

1. **Bài toán & Giao thức 8 mùa không rò rỉ (`L = 336 → H = 336`, `Δt = 30 phút`):**
   - Toàn bộ chuỗi 2 năm (`731` ngày = `35.088` bước/hộ) được chia thành **8 pha mùa liên tiếp** (2 vòng lặp đầy đủ 4 mùa để khắc phục lỗi thực nghiệm học liên tục 1 năm).
   - Trong từng pha mùa (`90–92` ngày), tách **hoàn toàn rời nhau** theo trình tự thời gian: `Train` (`42–44` cửa sổ trượt 1 ngày `stride = 48`) | `Val` (`1` tuần) | `Test` (`2` tuần không chồng lấp `stride = 336`, đồng thời kiểm chứng bổ sung bằng **Rolling-Origin mật độ cao `stride = 48`** = `8` cửa sổ/mùa/hộ, tổng `2.880` tuần London và `3.840` tuần Ausgrid) + `2` tuần đầu mùa kế tiếp cho đánh giá **Zero-Shot Re-entry**.
2. **Tiền xử lý dữ liệu & Đồ thị P2P:**
   - **Smart Meters in London:** Tuyển `45` hộ đại diện (`15 Affluent + 15 Comfortable + 15 Adversity`; `30 Std + 15 ToU`) giai đoạn `2012-01-01 → 2013-12-31`, tỷ lệ khuyết trung bình **`0,13%`**, `max_gap = 48` bước (`0` lỗ hổng dài). Đồ thị P2P theo `ACORN + Std/ToU` (`201` cạnh, liên thông $\lambda_2 = 1.339$).
   - **Ausgrid Solar Home:** Tuyển `60` hộ Prosumer (`20 Sydney + 20 CentralCoast + 20 Newcastle_Hunter`) giai đoạn `2011-06-01 → 2013-05-31`, độ sạch **`100,0%` (`0,0%` khuyết)**, khớp pha đỉnh phát mặt trời `GG` đúng **`12:00`**, gồm 3 kênh `GC`, `GG`, `Net_Load = GC - GG`. Đồ thị P2P theo khoảng cách GPS thực (`244` cạnh, trung vị `6,46 km`, liên thông $\lambda_2 = 0.033$).
3. **Kết quả định lượng kèm kiểm định thống kê (`03a` & `03b`):**
   - **Trục A (5 seeds `{42, 100, 2027, 7, 123}` + Paired Wilcoxon trên $N=45/60$ hộ):** `DeCoPatchTST` (`77.3K` params, `138.4 KB` FP16 — nhẹ hơn **`13.7×`** so với `PatchTSTOriginal`) thắng có ý nghĩa thống kê toàn bộ baseline neural trên cả 3 tác vụ tải dân cư (`p < 0.001`), tăng **`+5.2%`** Skill trung bình so với `PatchTSTOriginal`, và đạt **tương đương thống kê (statistical parity)** với `LightGBM` tập trung (`London p = 0.737`, `GC p = 0.105`, `Net_Load p = 0.139`). Riêng kênh phát điện mặt trời `GG` nhiều số 0 về đêm, `LightGBM` (`0.0616`, `p < 0.001`) và `DLinear` (`0.0659`, `p = 0.0058`) có MAE đơn mùa thấp hơn nhẹ so với `DeCoPatchTST` (`0.0668`), nhưng khi vào học cộng tác DFCL (Trục B), `DeCo-PatchTST` kéo `GG` MAE xuống còn **`0.0636`**.
   - **Trục B (3 seeds `{42, 100, 2027}` + Rolling-Origin `Roll48`):** `DeCo-PatchTST` (`173.0 KB` FP16 trung bình/vòng) đạt MAE thấp nhất cả 4/4 bài toán, giảm tới **`8.8%`** MAE so với `Centralized_FedAvg` (`GC`, `p = 0.015`), lật `BWT` sang dương trên cả 3 kênh Ausgrid (`+0.0028`, `+0.0038`, `+0.0050`), giảm `3.4×` quên trên London (`-0.0038 → -0.0011`), và **thắng có ý nghĩa thống kê cả `Joint_Offline_Oracle` trên cả 4/4 tác vụ dưới `Roll48`** (`p = 0.044, 0.025, 0.013, 0.011`).
   - **Ablation cô lập 7 biến thể (3 seeds, `V1`–`V7`):** Xác nhận minh bạch rằng **Tiny On-Device Replay (`V6`, $\le 12$ cửa sổ, $< 50\text{ KB}$)** là động cơ chống quên chính (`p < 10⁻³`) do neo giữ end-to-end cả shared backbone $\theta_i$ lẫn local head $\phi_i$; **EWC + Fisher-Gossip (`V7`)** đóng vai trò bổ trợ (cho `AVG MAE` và `Roll48` thấp nhất trên 3/3 bài toán, cải thiện `Y2-Reentry` so với `V6` trên 3/3 bài toán, đạt `p = 0.023` trên Ausgrid `GC`, và thu hẹp 95% CI `15%` trên London / `24%` trên `GC`).
   - **Cross-Hemisphere Transfer (`London → Ausgrid`, 3 seeds):** Báo cáo thẳng thắn là **kết quả âm dài hạn** — `Warm-Start (1.0×)` chỉ tăng tốc Round-1 validation, còn `Cold-Start` vẫn đạt MAE trung bình 8 mùa thấp nhất so với cả `Warm-Start (1.0×)` lẫn `Diff-LR (0.25×)` trên cả 3 kênh.
   - **Quyền riêng tư & Phạm vi mô phỏng:** Chỉ tuyên bố **raw-data localization** (không có bảo đảm hình thức DP/SecAgg) và nêu rõ thí nghiệm chạy mô phỏng đồng bộ 1 tiến trình GPU với tính toán byte FP16 giải tích.

---

## PHẦN 2: BẢNG SỐ LIỆU CHUẨN (Đồng bộ 100% với `paper_draft/main.tex`)

### Bảng 1: Trục A — So sánh Kiến trúc Dự báo 1 tuần (5 seeds, `Mean ± 95% CI`, kWh / 30 min)
*(In đậm mô hình neural hỗ trợ P2P tốt nhất mỗi cột; `LightGBM` tập trung để tham chiếu. Wilcoxon bắt cặp vs `DeCoPatchTST`: `*** p < 0.001`, `** p < 0.01`, `ns p ≥ 0.05`)*

| Mô hình | Tham số | Gói P2P (FP16) | London `energy` (`MAE ± CI` / `Skill%`) | Ausgrid `GC` (`MAE ± CI` / `Skill%`) | Ausgrid `GG` (`MAE ± CI` / `Skill%`) | Ausgrid `Net_Load` (`MAE ± CI` / `Skill%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SeasonalNaive` | `0` | `0.0 KB` | `0.1399` (`0.00%`) | `0.1801` (`0.00%`) | `0.0688` (`0.00%`) | `0.2213` (`0.00%`) |
| `LightGBM` *(tập trung)* | Cây | N/A | `0.1149 ± 0.0001 ns` (`+17.89%`) | `0.1559 ± 0.0004 ns` (`+13.42%`) | `0.0616 ± 0.0003 ***` (`+10.41%`) | `0.1859 ± 0.0003 ns` (`+15.99%`) |
| `DLinear (+RevIN)` | `226.5K` | `442.3 KB` | `0.1256 ± 0.0001 ***` (`+10.21%`) | `0.1633 ± 0.0001 ***` (`+9.35%`) | **`0.0659 ± 0.0008 **` (`+4.26%`)** | `0.1934 ± 0.0004 ***` (`+12.60%`) |
| `DirectLSTM (2L, h=64)` | `73.6K` | `143.7 KB` | `0.1168 ± 0.0001 ***` (`+16.53%`) | `0.1622 ± 0.0005 ***` (`+9.95%`) | `0.0703 ± 0.0007 ***` (`-2.15%`) | `0.1986 ± 0.0005 ***` (`+10.27%`) |
| `PatchTSTOriginal` | `974.2K` | `1,902.8 KB` | `0.1253 ± 0.0009 ***` (`+10.46%`) | `0.1637 ± 0.0013 ***` (`+9.13%`) | `0.0687 ± 0.0016 ***` (`+0.21%`) | `0.2005 ± 0.0016 ***` (`+9.42%`) |
| **`DeCoPatchTST (Ours)`** | **`77.3K`** | **`138.4 KB`** | **`0.1146 ± 0.0002` (`+18.08%`)** | **`0.1544 ± 0.0009` (`+14.27%`)** | `0.0668 ± 0.0007` (`+2.91%`) | **`0.1886 ± 0.0013` (`+14.80%`)** |

### Bảng 2: Trục B — So sánh 7 Phương pháp DFCL qua 8 mùa (`AVG ± CI` & `BWT`: 3 seeds; `Roll48` & Wilcoxon: seed `2027`)

| Phương pháp | Msg (KB) | London (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `GC` (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `GG` (`AVG ± CI` / `BWT` / `Roll48`) | Ausgrid `Net_Load` (`AVG ± CI` / `BWT` / `Roll48`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Local_Static` | `0.0` | `0.1240±0.0013` / `+0.0000` / `0.1253***` | `0.1740±0.0018` / `+0.0000` / `0.1733***` | `0.0802±0.0038` / `+0.0000` / `0.0809***` | `0.2251±0.0016` / `+0.0000` / `0.2246***` |
| `Local_Naive_CL` | `0.0` | `0.1201±0.0020` / `-0.0038` / `0.1220**` | `0.1657±0.0020` / `-0.0074` / `0.1646***` | `0.0681±0.0008` / `+0.0029` / `0.0690***` | `0.2019±0.0033` / `-0.0048` / `0.2032***` |
| `Centralized_FedAvg` | `151.1` | `0.1202±0.0032` / `-0.0008` / `0.1202 ns` | `0.1718±0.0043` / `+0.0003` / `0.1699*` | `0.0681±0.0015` / `+0.0041` / `0.0705***` | `0.2065±0.0073` / `+0.0069` / `0.2055*` |
| `Standard_Gossip` | `151.1` | `0.1195±0.0038` / `-0.0039` / `0.1195 ns` | `0.1641±0.0038` / `-0.0051` / `0.1616 ns` | `0.0667±0.0021` / `+0.0030` / `0.0686***` | `0.1980±0.0013` / `-0.0003` / `0.1976 ns` |
| `Decoupled_Gossip` | `138.4` | `0.1199±0.0020` / `-0.0046` / `0.1211**` | `0.1646±0.0028` / `-0.0082` / `0.1622***` | `0.0672±0.0025` / `+0.0031` / `0.0693***` | `0.1972±0.0039` / `-0.0021` / `0.1969**` |
| **`DeCo-PatchTST (Ours)`** | **`173.0`** | **`0.1175±0.0015` / `-0.0011` / `0.1193`** | **`0.1568±0.0018` / `+0.0028` / `0.1556`** | **`0.0636±0.0012` / `+0.0038` / `0.0643`** | **`0.1900±0.0032` / `+0.0050` / `0.1913`** |
| `Joint_Offline_Oracle` | `0.0` | `0.1204±0.0013` / `-0.0012` / `0.1211*` | `0.1597±0.0003` / `+0.0036` / `0.1581*` | `0.0644±0.0021` / `+0.0026` / `0.0651*` | `0.1935±0.0020` / `+0.0036` / `0.1938*` |

### Bảng 3: Ablation Cô lập 7 Biến thể (Đủ 3 seeds `{42, 100, 2027}` cho cả `AVG`, `Roll48` và Wilcoxon)

| Biến thể | Msg (KB) | London (`AVG ± CI` / `BWT` / `Y2-Re`) | Ausgrid `GC` (`AVG ± CI` / `BWT` / `Y2-Re`) | Ausgrid `Net_Load` (`AVG ± CI` / `BWT` / `Y2-Re`) |
| :--- | :---: | :---: | :---: | :---: |
| `V1`: Random Graph (cùng bậc) | `138.4` | `0.1199±0.0021` / `-0.0046` / `0.1114` | `0.1641±0.0031` / `-0.0078` / `0.1630` | `0.1973±0.0046` / `-0.0021` / `0.2088` |
| `V2`: Domain Graph (Decoupled) | `138.4` | `0.1199±0.0020` / `-0.0046` / `0.1116` | `0.1646±0.0028` / `-0.0082` / `0.1629` | `0.1972±0.0039` / `-0.0021` / `0.2087` |
| `V3`: `V2` + Cosine Similarity | `138.4` | `0.1198±0.0020` / `-0.0046` / `0.1116` | `0.1646±0.0029` / `-0.0082` / `0.1629` | `0.1971±0.0039` / `-0.0021` / `0.2089` |
| `V4`: `V3` + Local EWC Only | `138.4` | `0.1197±0.0016` / `-0.0045` / `0.1116` | `0.1644±0.0028` / `-0.0080` / **`0.1628`** | `0.1970±0.0040` / `-0.0020` / `0.2088` |
| `V5`: `V4` + Fisher-Gossip (No Replay) | `173.0` | `0.1198±0.0016` / `-0.0046` / `0.1116` | `0.1643±0.0029` / `-0.0080` / `0.1629` | `0.1973±0.0042` / `-0.0023` / `0.2089` |
| `V6`: `V3` + Tiny Replay Only | `138.4` | `0.1177±0.0017` / `-0.0011` / `0.1114` | `0.1570±0.0024` / `+0.0028` / `0.1634` | `0.1901±0.0030` / `+0.0051` / `0.2027` |
| **`V7`: Full DeCo-PatchTST (All)** | **`173.0`** | **`0.1175±0.0015`** / `-0.0011` / **`0.1111`** | **`0.1568±0.0018`** / `+0.0028` / `0.1629` | **`0.1900±0.0032`** / `+0.0050` / **`0.2022`** |

### Bảng 4: Công bằng Non-IID (`ACORN`) & Dịch chuyển Biểu giá Động (`dToU` 2013) trên London *(seed đại diện `42`)*

| Phương pháp | `Affluent` (8S) | `Comfortable` (8S) | `Adversity` (8S) | `Std` (Năm 2 – 2013) | `dToU` (Năm 2 – 2013) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Local_Naive_CL` | `0.1464` | `0.1020` | `0.1095` | `0.1217` | `0.1135` |
| `Centralized_FedAvg` | `0.1494` | `0.1031` | `0.1124` | `0.1242` | `0.1217` |
| `Standard_Gossip` | `0.1442` | `0.1022` | `0.1093` | `0.1212` | `0.1138` |
| `Decoupled_Gossip` | `0.1446` | `0.1031` | `0.1092` | `0.1215` | `0.1138` |
| **`DeCo-PatchTST (Ours)`** | **`0.1424`** | **`0.1003`** | **`0.1079`** | **`0.1200`** | **`0.1131`** *(−7.1% vs FedAvg)* |

### Bảng 5: Cross-Hemisphere Transfer (`London → Ausgrid`, 3 seeds) — Kết quả Âm Dài hạn

| Kênh Ausgrid | Khởi tạo | `S1 Rd-1 Val` | `8S AVG MAE ± 95% CI` | `BWT` |
| :--- | :--- | :---: | :---: | :---: |
| `Ausgrid GC` | `Cold-Start (1.0×)` | `0.1931` | **`0.1568 ± 0.0018`** | `+0.0028` |
| `Ausgrid GC` | `Warm-Start (1.0×)` | **`0.1901`** | `0.1576 ± 0.0020` | `+0.0034` |
| `Ausgrid GC` | `Warm-Start Diff-LR (0.25×)` | `0.1930` | `0.1578 ± 0.0014` | `+0.0031` |
| `Ausgrid GG` | `Cold-Start (1.0×)` | `0.1040` | **`0.0636 ± 0.0012`** | `+0.0038` |
| `Ausgrid GG` | `Warm-Start (1.0×)` | **`0.1037`** | `0.0648 ± 0.0011` | `+0.0029` |
| `Ausgrid GG` | `Warm-Start Diff-LR (0.25×)` | `0.1123` | `0.0651 ± 0.0003` | `+0.0030` |
| `Ausgrid Net_Load` | `Cold-Start (1.0×)` | `0.2479` | **`0.1900 ± 0.0032`** | `+0.0050` |
| `Ausgrid Net_Load` | `Warm-Start (1.0×)` | **`0.2441`** | `0.1914 ± 0.0029` | `+0.0055` |
| `Ausgrid Net_Load` | `Warm-Start Diff-LR (0.25×)` | `0.2508` | `0.1918 ± 0.0030` | `+0.0050` |

---

## PHẦN 3: BẢN THẢO ACM ĐẦY ĐỦ

Bản thảo LaTeX hoàn chỉnh chuẩn ACM `sigconf` đã được đặt tại:
- Mã nguồn LaTeX: `paper_draft/main.tex` & `paper_draft/references.bib` (19 tài liệu tham khảo chuẩn, 6 bảng, 6 hình vector PDF).
- Gói tải thẳng lên Overleaf: `paper_draft/iciit_overleaf_upload.zip`.
- *(Nhắc nhở: điền tên thật và email tác giả tại mục `TODO(AUTHORS)` trong `paper_draft/main.tex` trước khi nộp bài.)*
