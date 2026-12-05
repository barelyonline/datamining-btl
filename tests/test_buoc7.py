"""Kiểm thử Bước 7: app chạy không lỗi, đoán đúng câu chê, báo khi nhập rỗng."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class App(unittest.TestCase):
    def test_trang_dau_va_cau_che(self):
        at = AppTest.from_file(APP, default_timeout=120).run()
        self.assertFalse(at.exception)
        at.button[1].click().run()                     # ví dụ "Chê"
        at.checkbox[0].uncheck().run()                 # bỏ LIME cho nhanh
        next(b for b in at.button if b.label == "Phân tích").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Tiêu cực" in m.value for m in at.markdown))
        self.assertTrue(at.error)                      # có cảnh báo chăm sóc khách hàng

    def test_nhap_rong(self):
        at = AppTest.from_file(APP, default_timeout=120).run()
        next(b for b in at.button if b.label == "Phân tích").click().run()
        self.assertTrue(at.warning)


if __name__ == "__main__":
    unittest.main()
