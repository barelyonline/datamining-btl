"""Đường dẫn, hằng số và cách gán nhãn dùng chung cho cả project."""
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

GOC = Path(__file__).resolve().parents[1]          # thư mục code/
THU_MUC_DU_LIEU = GOC.parent / "data"              # Bài tập lớn/data
FILE_THO = THU_MUC_DU_LIEU / "finefoods.txt.gz"    # tải từ SNAP Stanford
FILE_BANG = THU_MUC_DU_LIEU / "reviews.parquet"    # bảng sau khi đọc file thô
FILE_SACH = THU_MUC_DU_LIEU / "reviews_clean.parquet"  # sau tiền xử lý, kèm cột chia mẫu
THU_MUC_KET_QUA = GOC / "outputs"
THU_MUC_MO_HINH = GOC / "models"

SEED = 2026

# Một đánh giá được đăng lặp cho nhiều mã sản phẩm: coi là trùng khi bốn cột này giống nhau.
KHOA_TRUNG = ["user_id", "time", "summary", "text"]

# Từ dừng tiếng Anh của scikit-learn, nhưng GIỮ LẠI từ phủ định và từ chỉ mức độ:
# EDA cho thấy "not bad", "not great" là dấu hiệu chính của nhãn trung lập.
GIU_LAI = {"no", "not", "nor", "never", "none", "nothing", "neither", "nobody", "nowhere",
           "cannot", "without", "but", "however", "very", "too", "only", "few", "more", "most",
           "less", "least", "against", "enough", "well"}
TU_DUNG = sorted(ENGLISH_STOP_WORDS - GIU_LAI)

# Đề 08: ba nhãn. Quy ước theo số sao.
NHAN = ("tieu_cuc", "trung_lap", "tich_cuc")
TEN_NHAN = {"tieu_cuc": "Tiêu cực", "trung_lap": "Trung lập", "tich_cuc": "Tích cực"}
MAU_NHAN = {"tieu_cuc": "#eb6834", "trung_lap": "#2a78d6", "tich_cuc": "#1baf7a"}


def dau_vao(bang):
    """Đầu vào chính đã chốt ở Bước 2: tiêu đề đã làm sạch, rồi nội dung đã làm sạch."""
    return (bang["tieu_de"] + " " + bang["van_ban"]).str.strip()


def nhan_tu_so_sao(so_sao):
    """1–2 sao: tiêu cực, 3 sao: trung lập, 4–5 sao: tích cực. Nhận số hoặc Series."""
    try:
        return so_sao.map(nhan_tu_so_sao)
    except AttributeError:
        so_sao = int(so_sao)
        if not 1 <= so_sao <= 5:
            raise ValueError(f"Số sao phải từ 1 đến 5, nhận {so_sao}")
        return "tieu_cuc" if so_sao <= 2 else "trung_lap" if so_sao == 3 else "tich_cuc"
