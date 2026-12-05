"""Kiểm thử Bước 5: cách tính điểm, đọc tham số đã chốt, và các tập chia không chồng nhau."""
import unittest

import numpy as np
import pandas as pd

from src.config import FILE_SACH
from src.danh_gia import diem, tham_so
from src.preprocess import chia_ngau_nhien


class Diem(unittest.TestCase):
    def test_macro_la_trung_binh_ba_lop(self):
        y = ["tieu_cuc", "trung_lap", "tich_cuc", "tich_cuc"]
        p = ["tieu_cuc", "tich_cuc", "tich_cuc", "tich_cuc"]
        d = diem(y, p)
        self.assertAlmostEqual(d["f1_tieu_cuc"], 1.0)
        self.assertAlmostEqual(d["f1_trung_lap"], 0.0)
        self.assertAlmostEqual(d["f1_tich_cuc"], 0.8)
        self.assertAlmostEqual(d["macro_f1"], 0.6)
        self.assertAlmostEqual(d["accuracy"], 0.75)


class ThamSo(unittest.TestCase):
    def test_doc_tham_so_buoc_4(self):
        self.assertIn("C", tham_so("tom_tat_tfidf.csv", "Linear SVM (TF-IDF)"))


class Chia(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = pd.read_parquet(FILE_SACH, columns=["nhan", "user_id", "nam", "chia_thoi_gian", "chia_nguoi_dung"])

    def test_seed_khac_cho_cach_chia_khac_va_khong_chong(self):
        a, c = chia_ngau_nhien(self.b, seed=1), chia_ngau_nhien(self.b, seed=2)
        self.assertFalse((a == c).all())
        self.assertEqual(set(a.unique()), {"train", "val", "test"})

    def test_nguoi_dung_khong_nam_hai_phia(self):
        b = self.b
        tr = set(b.loc[b["chia_nguoi_dung"] == "train", "user_id"])
        te = set(b.loc[b["chia_nguoi_dung"] == "test", "user_id"])
        self.assertEqual(len(tr & te), 0)

    def test_thoi_gian_test_la_2012(self):
        b = self.b
        self.assertTrue((b.loc[b["chia_thoi_gian"] == "test", "nam"] == 2012).all())
        self.assertTrue((b.loc[b["chia_thoi_gian"] == "train", "nam"] < 2012).all())


if __name__ == "__main__":
    unittest.main()
