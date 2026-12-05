"""Bước 2: tiền xử lý.

Thứ tự (mọi bước ở đây không học tham số từ dữ liệu, nên làm trên toàn bộ trước khi chia):
  1. Gán nhãn từ số sao.
  2. Bỏ đánh giá lặp cho nhiều sản phẩm (KHOA_TRUNG).
  3. Làm sạch văn bản.
  4. Bỏ nội dung sạch trùng nhau: nhóm nào có nhiều nhãn khác nhau thì bỏ cả nhóm,
     còn lại giữ một dòng. Nhờ vậy train và test không bao giờ có cùng một câu.
  5. Chia mẫu theo ba cách: ngẫu nhiên phân tầng, theo thời gian, theo người dùng.

Từ dừng KHÔNG bị xóa ở đây: cột văn bản sạch còn đủ từ, việc bỏ từ dừng (nếu có)
do bộ trích đặc trưng làm, để thí nghiệm đối chứng được.

Chạy (sau src.parse):  python -m src.preprocess
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .config import FILE_BANG, FILE_SACH, KHOA_TRUNG, SEED, THU_MUC_KET_QUA, nhan_tu_so_sao

RA = THU_MUC_KET_QUA / "tien_xu_ly"
NAM_KIEM_TRA = 2012

# Biểu tượng cảm xúc dạng ký tự: đổi thành chữ để mô hình học được.
BIEU_TUONG = [
    (r"(?<![\w/])[:;=]-?[)\]]+", " emo_smile "), (r"(?<![\w/])[:;=]-?d\b", " emo_laugh "),
    (r"(?<![\w/])[:;=]-?[(\[]+", " emo_sad "), (r"(?<![\w/])[:;=]-?p\b", " emo_tongue "),
    (r"<3", " emo_heart "),
]
# Viết tắt kiểu chat ("teencode" tiếng Anh) hay gặp trong dữ liệu.
TIENG_LONG = {"u": "you", "ur": "your", "gr8": "great", "luv": "love", "thx": "thanks",
              "pls": "please", "plz": "please", "b/c": "because", "w/o": "without", "w/": "with",
              "imo": "in my opinion", "omg": "oh my god", "btw": "by the way"}
# Mở rộng dạng rút gọn. "'s" để nguyên ý sở hữu nên chỉ bỏ dấu nháy.
RUT_GON = [(r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bshan't\b", "shall not"),
           (r"n't\b", " not"), (r"'re\b", " are"), (r"'m\b", " am"), (r"'ll\b", " will"),
           (r"'ve\b", " have"), (r"'d\b", " would"), (r"'s\b", "")]
# Viết thiếu dấu nháy: dont, cant...
THIEU_NHAY = {"dont": "do not", "doesnt": "does not", "didnt": "did not", "cant": "can not",
              "wont": "will not", "isnt": "is not", "wasnt": "was not", "arent": "are not",
              "werent": "were not", "couldnt": "could not", "wouldnt": "would not",
              "shouldnt": "should not", "havent": "have not", "hasnt": "has not", "aint": "is not"}


def lam_sach(van_ban: pd.Series) -> pd.Series:
    """Chuẩn hóa văn bản, giữ nguyên từ dừng và từ phủ định. Chạy theo cột cho nhanh."""
    s = van_ban.astype(str)
    s = s.str.replace(r"https?://\S+|www\.\S+", " ", regex=True)          # link trước biểu tượng ":/"
    s = s.str.replace(r"<[^>]+>", " ", regex=True)                          # thẻ HTML
    s = s.map(lambda x: unicodedata.normalize("NFKD", _thuc_the(x)))        # &eacute; -> é -> e + dấu
    s = s.str.encode("ascii", "ignore").str.decode("ascii")                  # bỏ dấu, ký tự ngoài ASCII
    s = s.str.lower().str.replace("’", "'", regex=False)
    for mau, thay in BIEU_TUONG:
        s = s.str.replace(mau, thay, regex=True)
    for mau, thay in RUT_GON:
        s = s.str.replace(mau, thay, regex=True)
    tra = {**TIENG_LONG, **THIEU_NHAY}
    # Không đổi chữ "u" trong "u.s." (theo sau là dấu chấm rồi chữ cái).
    mau_tu = (r"(?<![\w/])(" + "|".join(re.escape(k) for k in sorted(tra, key=len, reverse=True))
              + r")(?![\w/]|\.\w)")
    s = s.str.replace(mau_tu, lambda m: " " + tra[m.group(1)] + " ", regex=True)
    s = s.str.replace(r"([a-z])\1{2,}", r"\1\1", regex=True)                # soooo -> soo
    s = s.str.replace(r"[^a-z0-9_ ]+", " ", regex=True)                     # dấu câu, ký hiệu
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def _thuc_the(x):
    import html
    return html.unescape(x)


def lam_sach_bang(goc):
    """Trả về (bảng sạch, bảng đếm số dòng sau mỗi bước)."""
    dem = [("Bản gốc", len(goc))]
    b = goc.assign(nhan=nhan_tu_so_sao(goc["score"]))
    b = b.drop_duplicates(KHOA_TRUNG).copy()
    dem.append(("Bỏ đánh giá lặp cho nhiều sản phẩm", len(b)))

    b["van_ban"] = lam_sach(b["text"])
    b["tieu_de"] = lam_sach(b["summary"])
    b = b[b["van_ban"].str.len() > 0]
    dem.append(("Bỏ nội dung rỗng sau làm sạch", len(b)))

    so_nhan = b.groupby("van_ban")["nhan"].transform("nunique")
    b = b[so_nhan == 1]
    dem.append(("Bỏ nội dung giống nhau nhưng khác nhãn", len(b)))
    b = b.sort_values("review_id").drop_duplicates("van_ban").copy()
    dem.append(("Giữ một dòng cho mỗi nội dung giống nhau", len(b)))

    b["so_tu"] = b["van_ban"].str.count(" ") + 1
    b["nam"] = b["time"].dt.year
    cot = ["review_id", "product_id", "user_id", "time", "nam", "score", "nhan",
           "helpful_yes", "helpful_total", "summary", "text", "tieu_de", "van_ban", "so_tu"]
    return b[cot].reset_index(drop=True), pd.DataFrame(dem, columns=["buoc", "so_dong"])


def chia_ngau_nhien(b, seed=SEED):
    """70 / 10 / 20, phân tầng theo nhãn."""
    con, test = train_test_split(b.index, test_size=0.2, stratify=b["nhan"], random_state=seed)
    train, val = train_test_split(con, test_size=0.125, stratify=b.loc[con, "nhan"], random_state=seed)
    return _gan(b, train, val, test)


def chia_theo_thoi_gian(b, seed=SEED, nam=NAM_KIEM_TRA):
    """Test: mọi đánh giá năm 2012. Train và val: các năm trước, tỷ lệ 7:1, phân tầng."""
    cu = b.index[b["nam"] < nam]
    train, val = train_test_split(cu, test_size=0.125, stratify=b.loc[cu, "nhan"], random_state=seed)
    return _gan(b, train, val, b.index[b["nam"] >= nam])


def chia_theo_nguoi_dung(b, seed=SEED):
    """Khoảng 70 / 10 / 20, mỗi người dùng chỉ nằm ở một phần, cố giữ tỷ lệ nhãn."""
    gap = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    con, test = next(gap.split(b.index, b["nhan"], b["user_id"]))
    phu = b.iloc[con]
    gap = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
    train, val = next(gap.split(phu.index, phu["nhan"], phu["user_id"]))
    return _gan(b, phu.index[train], phu.index[val], b.index[test])


def _gan(b, train, val, test):
    nhom = pd.Series("", index=b.index, dtype="object")
    nhom[train], nhom[val], nhom[test] = "train", "val", "test"
    if (nhom == "").any():
        raise ValueError("Có dòng chưa được chia")
    return nhom


def bang_chia(b):
    dong = []
    for cot in ("chia_ngau_nhien", "chia_thoi_gian", "chia_nguoi_dung"):
        for phan in ("train", "val", "test"):
            o = b[cot] == phan
            ty_le = b.loc[o, "nhan"].value_counts(normalize=True)
            dong.append({"cach_chia": cot, "phan": phan, "so_dong": int(o.sum()),
                         "%_tong": 100 * o.mean(), **{f"%_{n}": 100 * ty_le.get(n, 0)
                                                      for n in ("tieu_cuc", "trung_lap", "tich_cuc")}})
    return pd.DataFrame(dong)


def chay():
    RA.mkdir(parents=True, exist_ok=True)
    b, dem = lam_sach_bang(pd.read_parquet(FILE_BANG))
    b["chia_ngau_nhien"] = chia_ngau_nhien(b)
    b["chia_thoi_gian"] = chia_theo_thoi_gian(b)
    b["chia_nguoi_dung"] = chia_theo_nguoi_dung(b)
    b.to_parquet(FILE_SACH, index=False)

    do_dai = b["so_tu"].describe(percentiles=[.001, .01, .5, .99, .999])
    chia = bang_chia(b)
    dem.to_csv(RA / "so_dong_tung_buoc.csv", index=False, encoding="utf-8")
    chia.to_csv(RA / "chia_mau.csv", index=False, encoding="utf-8")
    do_dai.to_frame("so_tu").to_csv(RA / "do_dai_sau_lam_sach.csv", encoding="utf-8")
    return b, dem, chia, do_dai


if __name__ == "__main__":
    b, dem, chia, do_dai = chay()
    print(dem.to_string(index=False))
    print("\nĐộ dài (số từ) sau làm sạch:")
    print(do_dai.round(1).to_string())
    print("\nChia mẫu:")
    print(chia.round(2).to_string(index=False))
    print(f"\nĐã lưu {FILE_SACH}")
