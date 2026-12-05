"""Kiểm thử Bước 4: pipeline không rò rỉ, nhân bản chỉ ở phần học, mã hóa và mạng Bi-LSTM."""
import unittest

import numpy as np
import torch
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.svm import LinearSVC

from src.bilstm import BiLSTM, ma_hoa
from src.mo_hinh_co_dien import tfidf_pipe


class MaHoa(unittest.TestCase):
    def test_cat_dem_va_tu_la(self):
        X, do = ma_hoa(["a b c d", "zzz"], {"a": 2, "b": 3}, 3)
        self.assertEqual(X.tolist(), [[2, 3, 1], [1, 0, 0]])     # c -> 1 (lạ), cắt ở 3 từ, 0 = đệm
        self.assertEqual(do.tolist(), [3, 1])

    def test_van_ban_rong_van_co_do_dai_1(self):
        _, do = ma_hoa([""], {}, 5)
        self.assertEqual(do.tolist(), [1])


class Mang(unittest.TestCase):
    def test_hinh_dang_dau_ra(self):
        mh = BiLSTM(np.random.rand(10, 8).astype(np.float32), 4, 0.3)
        x = torch.tensor([[2, 3, 0], [4, 5, 6]])
        self.assertEqual(tuple(mh(x, torch.tensor([2, 3])).shape), (2, 3))


class Pipe(unittest.TestCase):
    def test_vectorizer_hoc_trong_tung_lop(self):
        p = tfidf_pipe(LinearSVC(), (1, 1), 100)
        self.assertEqual(p.steps[0][0], "tfidf")
        self.assertEqual(p.steps[-1][0], "mh")

    def test_nhan_ban_chi_khi_hoc(self):
        p = Pipeline([("os", RandomOverSampler(random_state=0))])
        X, y = np.arange(10).reshape(-1, 1), np.array([0] * 8 + [1] * 2)
        p.steps.append(("mh", LinearSVC()))
        p = Pipeline(p.steps)
        p.fit(X, y)
        self.assertEqual(len(p.predict(X)), 10)                  # dự đoán không đổi số dòng
        self.assertEqual(len(RandomOverSampler(random_state=0).fit_resample(X, y)[1]), 16)


if __name__ == "__main__":
    unittest.main()
