"""說明書第 6 章必須和 run_backtest.py 的輸出一致（不手抄數字）"""
import importlib.util
import unittest

from robo_core import config

spec = importlib.util.spec_from_file_location("gen", config.CODE_DIR / "產生說明書結果章.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


class ManualResults(unittest.TestCase):
    def test_chapter6_is_up_to_date(self):
        self.assertEqual(gen.main(["--check"]), 0, "說明書第 6 章過期：執行 /usr/bin/python3 產生說明書結果章.py")

    def test_table_aligns_wide_characters(self):
        t = gen.table([["王阿姨", "1"], ["ab", "22"]], ["客戶", "值"])
        lines = t.splitlines()[1:-1]
        self.assertEqual(lines[1], "王阿姨  1")
        self.assertEqual(lines[2], "ab      22")


if __name__ == "__main__":
    unittest.main()
