"""Kiểm thử Bước 1: đọc file thô và gán nhãn.

Cần có data/finefoods.txt.gz và đã chạy `python -m src.parse`.
Chạy từ thư mục code:  python -m unittest -v
"""
import gzip
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.config import FILE_BANG, KHOA_TRUNG, nhan_tu_so_sao
from src.parse import doc_ban_ghi, doc_file_tho, giai_ma

MAU = b"""product/productId: B001
review/userId: U1
review/profileName: An
review/helpfulness: 3/4
review/score: 5.0
review/time: 1300000000
review/summary: Great
review/text: Very good.<br />Would buy
again.

product/productId: B002
review/userId: U2
review/profileName: Bao
review/helpfulness: 0/0
review/score: 3.0
review/time: 1300000001
review/summary:
review/text: It's ok \xc3\xa9 \xe9

"""


class DocFile(unittest.TestCase):
    def test_giai_ma_tung_dong(self):
        self.assertEqual(giai_ma(b"abc"), ("abc", "ascii"))
        self.assertEqual(giai_ma("Peña".encode("utf-8")), ("Peña", "utf-8"))
        self.assertEqual(giai_ma("Peña".encode("cp1252")), ("Peña", "cp1252"))

    def test_mau_nho(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mau.txt.gz"
            p.write_bytes(gzip.compress(MAU))
            bang, thong_ke = doc_file_tho(p)
        self.assertEqual(len(bang), 2)
        self.assertEqual(bang.loc[0, "text"], "Very good.<br />Would buy again.")
        self.assertEqual(thong_ke["dong_noi_tiep"], 1)
        self.assertEqual(bang.loc[1, "summary"], "")
        self.assertEqual((bang.loc[0, "helpful_yes"], bang.loc[0, "helpful_total"]), (3, 4))
        self.assertEqual(bang["score"].tolist(), [5, 3])
        self.assertEqual(str(bang.loc[0, "time"]), "2011-03-13 07:06:40")

    def test_ban_ghi_khong_bi_cat(self):
        ban_ghi = list(doc_ban_ghi(io.BytesIO(MAU)))
        self.assertEqual([b["product_id"] for b in ban_ghi], ["B001", "B002"])


class BangDaDoc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bang = pd.read_parquet(FILE_BANG)

    def test_so_luong_khop_cong_bo(self):
        b = self.bang
        self.assertEqual(len(b), 568_454)
        self.assertEqual(b["user_id"].nunique(), 256_059)
        self.assertEqual(b["product_id"].nunique(), 74_258)
        self.assertEqual(b["score"].value_counts().sort_index().tolist(),
                         [52_268, 29_769, 42_640, 80_655, 363_122])

    def test_khong_thieu_khong_loi_ma(self):
        self.assertFalse(self.bang.isna().any().any())
        self.assertFalse(self.bang["text"].str.contains("�").any())

    def test_so_dong_sau_khi_bo_trung(self):
        self.assertEqual(len(self.bang.drop_duplicates(KHOA_TRUNG)), 395_131)


class GanNhan(unittest.TestCase):
    def test_quy_uoc(self):
        self.assertEqual([nhan_tu_so_sao(s) for s in range(1, 6)],
                         ["tieu_cuc", "tieu_cuc", "trung_lap", "tich_cuc", "tich_cuc"])
        self.assertEqual(nhan_tu_so_sao(pd.Series([1, 3, 5])).tolist(),
                         ["tieu_cuc", "trung_lap", "tich_cuc"])
        with self.assertRaises(ValueError):
            nhan_tu_so_sao(0)


if __name__ == "__main__":
    unittest.main()
