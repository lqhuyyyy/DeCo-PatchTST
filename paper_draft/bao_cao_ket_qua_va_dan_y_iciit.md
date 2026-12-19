# Báo cáo Tổng hợp Kết quả Thực nghiệm & Bản đồ Số liệu Bài báo ICIIT 2027 (ACM / Scopus)

**Đề tài:** *DeCo-PatchTST: Lightweight Decoupled Gossip and Dual-Scope Continual Consolidation for Week-Ahead Residential Load Forecasting*  
*(Đã đồng bộ 100% với bản thảo LaTeX `paper_draft/main.tex` sau khi hoàn thành toàn bộ Gói A — `04a` + `04b`)*

---

## PHẦN 1: TÓM TẮT ĐIỀU HÀNH BÁO CÁO TIẾN ĐỘ (SAU NÂNG CẤP GÓI A)

1. **Trục A — Kiến trúc nhẹ, đối chiếu SOTA mới (`iTransformer`, `TSMixer`) & chặn không âm PV (`ReLU`) (5 seeds `{42, 100, 2027, 7, 123}`):**
   - `DeCoPatchTST` (`77.3K` params, `138.4 KB` FP16) nhẹ hơn **`13.7×`** so với `PatchTSTOriginal` (`1,902.8 KB`) và **`5.0–5.3×`** so với `iTransformer` (`686.9 KB`) / `TSMixer` (`733.0 KB`).
   - Thắng có ý nghĩa thống kê toàn bộ `DLinear`, `DirectLSTM`, `PatchTSTOriginal` trên 3 tác vụ tải dân cư (`p < 0.001`), đạt **tương đương thống kê** với cả `LightGBM` tập trung (`p > 0.10`) lẫn `iTransformer` (`p > 0.08`), và thắng cả `iTransformer` (`p = 4.5e-5`) lẫn `TSMixer` (`p = 3.1e-10`) trên PV `GG`.
   - **Đột phá PV `GG` với `ReLU` (`0` tham số thêm):** Kéo MAE từ `0.0668 → 0.0608 ± 0.0005` (`Skill +11.57%`, `p = 1.6e-11`, **vượt cả `LightGBM 0.0616` và mọi mô hình khác**), đồng thời kéo **`sMAPE` từ `115.3%` xuống `33.7%`**.
2. **Trục B — Đủ 3 seeds cho cả `AVG`, `Roll48`, `Wilcoxon` & đối chiếu công bằng `FedProx` + `FedAvg+CL`:**
   - Gộp đủ **3 seeds `{42, 100, 2027}`** (khớp tái lập `8.33e-17` giữa `04b` và `02`): `DeCo-PatchTST` thắng có ý nghĩa thống kê cả `Centralized_FedAvg` (`p < 0.034`), `Centralized_FedProx` (`p < 0.022`), `Decoupled_Gossip` (`p < 10⁻³`), và `Joint_Offline_Oracle` (`p < 0.011` Std / `p < 0.007` Roll48) trên **cả 4/4 bài toán**.
   - So với **`Centralized_FedAvg+CL`** (Server tập trung được trang bị full-model EWC + Tiny Replay y hệt): `DeCo-PatchTST` không cần server vẫn đạt MAE và `Roll48` thấp hơn cả 4/4 bài toán (`-6.8%` trên Ausgrid `GC`, `-5.5%` trên `Net_Load`) với **95% CI hẹp hơn `2–3×`**.
   - Với `ReLU` trên PV `GG` (DFCL 3 seeds): MAE giảm xuống **`0.0599 ± 0.0007`** (`Roll48 0.0605`, `p = 1.6e-11`), **`sMAPE` từ `113.7%` xuống `34.8%`**.
3. **Đột phá thuật toán `Dual-Scope EWC` (Bảo vệ cả Shared Backbone $\theta_i$ lẫn Local Head $\phi_i$, `0 KB` băng thông thêm):**
   - **Không dùng Replay (`|B| = 0`, `0 KB` lịch sử):** Hạ MAE từ `0.1198 → 0.1187` trên London (**`p = 4.5e-7`**) và `0.1643 → 0.1626` trên Ausgrid `GC` (**`p = 3.0e-9`**), đạt `Y2-Reentry` tốt nhất (`0.1106` / `0.1621`), thậm chí thắng cả `Replay-4 Only` trên London (`0.1187 vs 0.1196`) mà không lưu 1 cửa sổ lịch sử nào.
   - **Bộ nhớ hẹp (`|B| ≤ 4`, `16.5 KB`):** Thắng `Replay-Only` trên cả London (`p = 3.2e-5`) và Ausgrid `GC` (`p = 0.0011`).
   - **Bản đầy đủ (`|B| ≤ 12`):** Cải thiện tiếp vượt `V7` trên cả London (`0.1175 → 0.1171`, `BWT = -0.0008`, **`p = 1.4e-5`**) và Ausgrid `GC` (`0.1568 → 0.1565`, `BWT = +0.0030`, **`p = 0.0014`**).
4. **Độ nhạy siêu tham số & Non-IID đa seed:**
   - **Non-IID London (ACORN 3 seeds; Y2 `dToU` seeds `42, 100`):** `DeCo-PatchTST` giảm MAE nhóm biểu giá động `dToU` **`-6.2%`** so với `FedAvg` (`0.1133 vs 0.1208`, `p = 0.017`), **`-6.4%`** so với `FedProx` (`0.1210`) và **`-5.3%`** so với `FedAvg+CL` (`0.1197`).
   - **Sensitivity Grid $4\times 4$ đủ 3 seeds trên London:** `AVG MAE` cực ổn định (`0.11740–0.11773`, biến thiên `0.285%`), 95% CI thu hẹp đơn điệu **`-24%`** (`±0.00171 → ±0.00130`) và `Y2-Reentry` giảm đơn điệu `0.11144 → 0.11094`.

---

## PHẦN 2: BẢN THẢO ACM & GÓI OVERLEAF HOÀN CHỈNH

- Bản thảo LaTeX chuẩn ACM `sigconf`: `paper_draft/main.tex` & `paper_draft/references.bib` (21 tài liệu tham khảo chuẩn, 7 bảng, 7 hình vector PDF, 0 lỗi audit).
- Gói tải thẳng lên Overleaf: `paper_draft/iciit_overleaf_upload.zip`.
- *(Nhắc nhở: thay tên thật và email tác giả tại dòng `TODO(AUTHORS)` trong `paper_draft/main.tex` trước khi nộp bản cuối lên hệ thống ICIIT 2027 trước `22:59` tối `20/12/2026` giờ VN.)*
