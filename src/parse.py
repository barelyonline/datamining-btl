"""Bước 1a: đọc file thô của SNAP thành một bảng, không sửa nội dung.

File thô gồm các bản ghi cách nhau bằng dòng trống, mỗi dòng dạng
"review/score: 5.0". Những gì đã biết về file:
  - Phần lớn văn bản dùng bảng mã cp1252, một vài dòng là UTF-8, nên giải mã
    từng dòng: thử UTF-8 trước, không được thì cp1252.
  - Vài bản ghi có giá trị bị xuống dòng; dòng thừa được nối vào trường trước.
  - Một đánh giá có thể lặp lại cho nhiều mã sản phẩm. Bước này giữ nguyên,
    việc bỏ trùng thuộc Bước 2.

Chạy:  python -m src.parse
"""
import gzip

import numpy as np
import pandas as pd

from .config import FILE_BANG, FILE_THO

TRUONG = {
    "product/productId": "product_id",
    "review/userId": "user_id",
    "review/profileName": "profile_name",
    "review/helpfulness": "helpfulness",
    "review/score": "score",
    "review/time": "time",
    "review/summary": "summary",
    "review/text": "text",
}


def giai_ma(dong):
    """Bytes của một dòng -> chuỗi. Trả về (chuỗi, cách giải mã)."""
    if dong.isascii():
        return dong.decode("ascii"), "ascii"
    try:
        return dong.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return dong.decode("cp1252", errors="replace"), "cp1252"


def doc_ban_ghi(dong_bytes):
    """Sinh từng bản ghi (dict tên cột -> chuỗi) và thống kê lúc đọc."""
    thong_ke = {"ascii": 0, "utf-8": 0, "cp1252": 0, "dong_noi_tiep": 0}
    ban_ghi, truong_cuoi = {}, None
    for dong in dong_bytes:
        chuoi, cach = giai_ma(dong.rstrip(b"\r\n"))
        thong_ke[cach] += 1
        if not chuoi:
            continue
        khoa, co_tach, gia_tri = chuoi.partition(": ")
        if not co_tach and chuoi.endswith(":"):        # trường rỗng, ví dụ "review/summary:"
            khoa, co_tach, gia_tri = chuoi[:-1], ":", ""
        if co_tach and khoa in TRUONG:
            if khoa == "product/productId" and ban_ghi:
                yield ban_ghi
                ban_ghi = {}
            ban_ghi[TRUONG[khoa]] = gia_tri
            truong_cuoi = TRUONG[khoa]
        else:                                          # phần giá trị bị xuống dòng
            thong_ke["dong_noi_tiep"] += 1
            ban_ghi[truong_cuoi] += " " + chuoi
    if ban_ghi:
        yield ban_ghi
    doc_ban_ghi.thong_ke = thong_ke


def doc_file_tho(duong_dan=FILE_THO):
    """Đọc file .txt.gz của SNAP thành DataFrame với kiểu dữ liệu phù hợp."""
    with gzip.open(duong_dan, "rb") as f:
        bang = pd.DataFrame.from_records(list(doc_ban_ghi(f)), columns=list(TRUONG.values()))
    thong_ke = dict(doc_ban_ghi.thong_ke)

    thieu = bang.isna().any(axis=1).sum()
    if thieu:
        raise ValueError(f"{thieu} bản ghi thiếu trường")

    co_ich = bang.pop("helpfulness").str.split("/", expand=True).astype("int32")
    bang.insert(3, "helpful_yes", co_ich[0])
    bang.insert(4, "helpful_total", co_ich[1])
    bang["score"] = bang["score"].astype(float).astype("int8")
    bang["time"] = pd.to_datetime(bang["time"].astype("int64"), unit="s")
    bang.insert(0, "review_id", np.arange(len(bang), dtype="int32"))
    return bang, thong_ke


if __name__ == "__main__":
    bang, thong_ke = doc_file_tho()
    FILE_BANG.parent.mkdir(parents=True, exist_ok=True)
    bang.to_parquet(FILE_BANG, index=False)
    print(f"Đọc {len(bang):,d} đánh giá, {bang.shape[1]} cột -> {FILE_BANG}")
    print("Số dòng theo cách giải mã và dòng nối tiếp:", thong_ke)
    print(bang.dtypes.to_string())
