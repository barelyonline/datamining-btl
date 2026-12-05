# Phân tích cảm xúc đánh giá khách hàng thương mại điện tử

Bài tập lớn môn Khai phá dữ liệu (CO3029), học kỳ 261, **đề tài 08**.
Bộ dữ liệu: **Amazon Fine Food Reviews** (568.454 đánh giá, 1999–2012).

Phân loại mỗi đánh giá thành ba nhãn theo số sao: **tiêu cực** (1–2 sao), **trung lập** (3 sao),
**tích cực** (4–5 sao); so sánh Naive Bayes đa thức, Linear SVM, Random Forest, hồi quy logistic
và Bi-LSTM trên TF-IDF n-gram 1–3 và Word2Vec/FastText; dashboard Streamlit cảnh báo bình luận tiêu cực.

**App trực tuyến:** https://datamining-btl.streamlit.app (bản trên mạng chỉ có Linear SVM; Bi-LSTM chạy khi cài PyTorch trên máy).

## Kết quả chính (tập test, 78.594 đánh giá)

| Mô hình | Macro-F1 | F1 tiêu cực | F1 trung lập | F1 tích cực |
|---|---|---|---|---|
| **Linear SVM (TF-IDF 1–3 gram)** | **0,745** | 0,798 | 0,482 | 0,955 |
| Bi-LSTM (Word2Vec khởi tạo) | 0,741 | 0,796 | 0,481 | 0,947 |
| Hồi quy logistic (TF-IDF) | 0,726 | 0,777 | 0,456 | 0,947 |
| Naive Bayes đa thức (TF-IDF) | 0,691 | 0,747 | 0,381 | 0,944 |
| Random Forest (TF-IDF) | 0,650 | 0,700 | 0,319 | 0,932 |
| Linear SVM (Word2Vec trung bình) | 0,644 | 0,675 | 0,337 | 0,920 |
| Luôn đoán lớp đông nhất | 0,292 | 0 | 0 | 0,876 |

- Lặp 6 lần chia ngẫu nhiên: Linear SVM 0,746 ± 0,003, Bi-LSTM 0,742 ± 0,003 (4 lần).
- Chia theo thời gian (test = năm 2012) và theo người dùng: Linear SVM vẫn 0,746.
- Lớp trung lập khó nhất ở mọi mô hình. Chi tiết trong báo cáo và trang «So sánh mô hình» của app.

## Chạy app

Cần Python 3.12. Trong thư mục `code`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

App dùng mô hình đã học sẵn trong `models/` (Linear SVM 7 MB, Bi-LSTM 14 MB) và luồng mẫu
`data_mau/danh_gia_moi.csv` (500 đánh giá năm 2012 thuộc tập test). Muốn dùng Bi-LSTM thì cài thêm
PyTorch (xem cuối `requirements.txt`); không có PyTorch thì app chỉ hiện Linear SVM.

Ba trang:

1. **Phân tích một đánh giá**: nhập tiêu đề và nội dung, xem nhãn, điểm và từ ảnh hưởng (LIME).
2. **Dashboard cảnh báo**: quét luồng bình luận mới hoặc file CSV, liệt kê bình luận tiêu cực cần xử lý, tải danh sách về.
3. **So sánh mô hình**: bảng kết quả, ma trận nhầm lẫn, hệ số Linear SVM, LIME.

## Chạy lại từ đầu

1. Tải `finefoods.txt.gz` (116 MB) từ [SNAP](https://snap.stanford.edu/data/web-FineFoods.html)
   vào thư mục `../data/` (ngang hàng với `code`).
2. Chạy trong thư mục `code`, đúng thứ tự (thời gian đo trên máy 16 luồng, RAM 24 GB, RTX 4060 Laptop):

| Lệnh | Việc | Thời gian |
|---|---|---|
| `python -m src.parse` | Đọc file thô thành bảng | vài phút |
| `python -m src.eda` | Thống kê, hình EDA (`outputs/eda`) | vài phút |
| `python -m src.preprocess` | Gán nhãn, bỏ trùng, làm sạch, ba cách chia mẫu | vài phút |
| `python -m src.doi_chung_tien_xu_ly` | Thí nghiệm đối chứng tiền xử lý | vài chục phút |
| `python -m src.features` | So sánh TF-IDF, học Word2Vec và FastText | vài chục phút |
| `python -m src.mo_hinh_co_dien` | GridSearchCV 5 lớp cho các mô hình cổ điển | khoảng 4 giờ |
| `python -m src.bilstm` | Lưới 8 cấu hình Bi-LSTM (GPU) | khoảng 1,5 giờ |
| `python -m src.danh_gia test seed chia hinh` | Đánh giá trên test, nhiều seed, các cách chia | khoảng 1,2 giờ |
| `python -m src.danh_gia gpu` | Bi-LSTM trên các cách chia (GPU) | khoảng 1,3 giờ |
| `python -m src.giai_thich` | Hệ số SVM, độ quan trọng RF, LIME | 5 phút |

Mọi bước cố định seed 2026. Tập test chỉ được dùng từ `src.danh_gia` trở đi.

Kiểm thử: `python -m unittest` (38 kiểm thử; một số cần dữ liệu và mô hình đã tạo ở trên).

## Cấu trúc

```
code/
  app.py                  ứng dụng Streamlit
  src/
    config.py             đường dẫn, seed, nhãn, đầu vào = tiêu đề + nội dung
    parse.py              đọc file SNAP (cp1252, bản ghi xuống dòng)
    eda.py                thống kê và hình mô tả
    preprocess.py         làm sạch, bỏ trùng, chia ngẫu nhiên / thời gian / người dùng
    doi_chung_tien_xu_ly.py  thí nghiệm đối chứng các bước tiền xử lý
    features.py           TF-IDF, Word2Vec, FastText, vector trung bình
    mo_hinh_co_dien.py    MNB, Linear SVM, hồi quy logistic, Random Forest + GridSearchCV
    bilstm.py             Bi-LSTM (PyTorch)
    danh_gia.py           đánh giá trên test, nhiều seed, cách chia, phân tích lỗi
    giai_thich.py         hệ số, độ quan trọng, LIME
  models/                 mô hình đã học (Random Forest và Word2Vec/FastText không đẩy lên vì quá nặng)
  outputs/                bảng CSV và hình của từng bước
  data_mau/               luồng bình luận mẫu cho dashboard
  tests/                  kiểm thử theo từng bước
```

## Dữ liệu

J. McAuley, J. Leskovec. *From amateurs to connoisseurs: modeling the evolution of user expertise
through online reviews.* WWW 2013. Dữ liệu tải tại SNAP, Stanford. Kho mã này chỉ chứa 500 đánh giá mẫu
để chạy demo, không chứa bộ dữ liệu gốc.

## Sử dụng công cụ AI

Có dùng trợ lý AI (Claude) trong quá trình làm. Phạm vi sử dụng được kê khai cụ thể trong
mục 8.4 của báo cáo.
