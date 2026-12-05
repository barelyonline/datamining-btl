"""Kiểm thử Bước 6: làm sạch đầu vào cho app, hàm điểm SVM giữ đúng nhãn, LIME chạy được."""
import unittest

import joblib
import numpy as np

from src.config import NHAN, THU_MUC_MO_HINH
from src.giai_thich import giai_thich_lime, ham_xs_svm, lam_sach_dau_vao

CAU = ["great coffee highly recommended", "terrible taste not worth it",
       "it is ok but not great", "not bad at all would buy again"]


class DauVao(unittest.TestCase):
    def test_giong_cach_lam_sach_khi_hoc(self):
        self.assertEqual(lam_sach_dau_vao("Not bad!", "It's <br />OK :)"), "not bad it ok emo_smile")   # "'s" bị bỏ như ở Bước 2

    def test_tieu_de_rong(self):
        self.assertEqual(lam_sach_dau_vao("", "Great"), "great")


class DiemSVM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svm = joblib.load(THU_MUC_MO_HINH / "svm_tfidf.joblib")
        cls.ham = staticmethod(ham_xs_svm(cls.svm))

    def test_argmax_trung_nhan_svm(self):
        p = self.ham(CAU)
        np.testing.assert_allclose(p.sum(1), 1, rtol=1e-6)
        self.assertEqual(list(np.array(NHAN)[p.argmax(1)]), list(self.svm.predict(CAU)))

    def test_lime_tra_ve_tu_trong_cau(self):
        nhan, p, w = giai_thich_lime(self.ham, CAU[1], so_tu=4, so_mau=300)
        self.assertEqual(nhan, "tieu_cuc")
        self.assertTrue(all(t in CAU[1].split() for t, _ in w))


if __name__ == "__main__":
    unittest.main()
