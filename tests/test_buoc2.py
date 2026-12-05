"""Kiểm thử Bước 2: làm sạch, bỏ trùng và chia mẫu.

Cần đã chạy `python -m src.preprocess`.
"""
import unittest

import pandas as pd

from src.config import FILE_SACH, NHAN, TU_DUNG
from src.preprocess import NAM_KIEM_TRA, lam_sach

CACH_CHIA = ("chia_ngau_nhien", "chia_thoi_gian", "chia_nguoi_dung")


class LamSach(unittest.TestCase):
    def sach(self, x):
        return lam_sach(pd.Series([x])).iloc[0]

    def test_giu_va_mo_rong_phu_dinh(self):
        self.assertEqual(self.sach("NOT bad, I didn't like it, can't wait"),
                         "not bad i did not like it can not wait")
        self.assertEqual(self.sach("dont buy, it wont last"), "do not buy it will not last")

    def test_bo_html_link_thuc_the(self):
        self.assertEqual(self.sach("Great<br /><br />see http://a.com/x?y=1 &quot;Caf&eacute;&quot;"),
                         "great see cafe")

    def test_bieu_tuong_va_tieng_long(self):
        self.assertEqual(self.sach("gr8 :) u know :( lol"), "great emo_smile you know emo_sad lol")
        self.assertEqual(self.sach("made in the U.S.A."), "made in the u s a")

    def test_chu_keo_dai(self):
        self.assertEqual(self.sach("Soooo goooood!!!"), "soo good")

    def test_tu_dung_giu_phu_dinh(self):
        for tu in ("not", "no", "never", "but", "very", "too"):
            self.assertNotIn(tu, TU_DUNG)
        self.assertIn("the", TU_DUNG)


class BangSach(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = pd.read_parquet(FILE_SACH)

    def test_so_dong_va_khong_trung(self):
        self.assertEqual(len(self.b), 392_968)
        self.assertTrue(self.b["van_ban"].is_unique)
        self.assertTrue(self.b["review_id"].is_unique)
        self.assertFalse((self.b["van_ban"].str.len() == 0).any())
        self.assertEqual(set(self.b["nhan"]), set(NHAN))

    def test_cac_phan_khong_chung_noi_dung(self):
        for cot in CACH_CHIA:
            phan = {p: set(self.b.loc[self.b[cot] == p, "van_ban"]) for p in ("train", "val", "test")}
            self.assertFalse(phan["train"] & phan["test"], cot)
            self.assertFalse(phan["train"] & phan["val"], cot)
            self.assertEqual(sum(map(len, phan.values())), len(self.b), cot)

    def test_chia_nguoi_dung_khong_chung_nguoi(self):
        nguoi = {p: set(self.b.loc[self.b["chia_nguoi_dung"] == p, "user_id"]) for p in ("train", "val", "test")}
        self.assertFalse(nguoi["train"] & nguoi["test"])
        self.assertFalse(nguoi["train"] & nguoi["val"])
        self.assertFalse(nguoi["val"] & nguoi["test"])

    def test_chia_thoi_gian(self):
        nam = self.b.groupby("chia_thoi_gian")["nam"].agg(["min", "max"])
        self.assertEqual(nam.loc["test", "min"], NAM_KIEM_TRA)
        self.assertLess(nam.loc["train", "max"], NAM_KIEM_TRA)
        self.assertLess(nam.loc["val", "max"], NAM_KIEM_TRA)

    def test_ty_le_nhan_giu_nguyen_khi_chia_ngau_nhien(self):
        chung = self.b["nhan"].value_counts(normalize=True)
        for p in ("train", "val", "test"):
            phan = self.b.loc[self.b["chia_ngau_nhien"] == p, "nhan"].value_counts(normalize=True)
            self.assertLess((phan - chung).abs().max(), 0.001, p)


if __name__ == "__main__":
    unittest.main()
