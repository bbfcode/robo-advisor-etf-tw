"""
儀表板測試：用 Streamlit 內建的 AppTest 在沒有瀏覽器的情況下執行介面，確認不報錯、互動有反應、
而且顯示的數字等於服務層的結果（介面不能自己算出不同的數字）。沒有安裝 streamlit 時自動略過。
"""
import json
import unittest

import pandas as pd
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
except Exception:                                    # pragma: no cover
    AppTest = None

from robo_core import config, market, profiling, registry, service

APP = str(Path(__file__).resolve().parents[2] / "dashboard" / "app.py")
SIM = list(profiling.SIM_INVESTORS)


def _run(at):
    at.run()
    return at


def _metrics(at):
    return {m.label: m.value for m in at.metric}


@unittest.skipIf(AppTest is None, "沒有安裝 streamlit，略過介面測試")
class Dashboard(unittest.TestCase):
    def test_default_renders_without_error(self):
        at = _run(AppTest.from_file(APP, default_timeout=120))
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertEqual(len(at.tabs), 7)

    def test_rebalance_monitor_tab_shows_log_matching_service_layer(self):
        """監控分頁的交易紀錄筆數 = 直接用 robo_core 算出來的筆數（介面不自己算）"""
        from robo_core import rebalance
        at = _run(AppTest.from_file(APP, default_timeout=120))
        self.assertEqual(at.tabs[6].label, "再平衡監控")
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        # 預設客戶是側欄選單的第一位模擬客戶、預設方法（風險平價）、區間式 5 百分點、成本 0.3%
        md = market.load_market()
        tg = service.build(profiling.SIM_INVESTORS[list(profiling.SIM_INVESTORS)[0]], config.DEFAULT_METHOD)["targets"]
        sim = rebalance.simulate(md.returns, tg, "band", band=0.05, cost=0.003)
        from robo_core import ledger
        want = ledger.run(sim, list(tg.columns))["trades"]
        frames = [d.value for d in at.dataframe if list(d.value.columns[:3]) == ["日期", "標的", "買賣"]]
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(frames[0]), len(want))

    def test_new_registered_module_gets_its_own_tab(self):
        """註冊一個新模組，儀表板不改程式就自動多一個分頁，顯示模組算出的內容"""
        registry.register_analysis("t_dash", "測試新模組", lambda ctx: {"定存比例": float(ctx.w6[-1])}, order=99)
        try:
            at = _run(AppTest.from_file(APP, default_timeout=120))
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            self.assertEqual(len(at.tabs), 8)
            self.assertEqual(at.tabs[7].label, "測試新模組")
        finally:
            registry.ANALYSES.pop("t_dash", None)

    def test_bl_method_adds_tab_and_matches_service(self):
        at = _run(AppTest.from_file(APP, default_timeout=120))
        at.sidebar.selectbox[0].select("林同學（22 歲，大學生）").run()
        at.sidebar.radio[0].set_value("BL").run()
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertEqual(len(at.tabs), 8)
        self.assertEqual(at.tabs[7].label, "觀點（BL）")
        self.assertEqual(at.tabs[6].label, "再平衡監控")
        want = service.build(profiling.SIM_INVESTORS["林同學（22 歲，大學生）"], "BL", with_oos=False)
        self.assertEqual(_metrics(at)["組合年化波動"], f"{want['alloc']['vol'] * 100:.1f}%")

    def test_bl_view_slider_changes_allocation(self):
        at = _run(AppTest.from_file(APP, default_timeout=120))
        at.sidebar.selectbox[0].select("林同學（22 歲，大學生）").run()
        at.sidebar.radio[0].set_value("BL").run()
        before = _metrics(at)["預期年報酬（僅供參考）"]
        [s for s in at.sidebar.slider if s.key == "v_q0"][0].set_value(15.0).run()        # 把「0050 只有 6%」改成 15%
        self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
        self.assertNotEqual(_metrics(at)["預期年報酬（僅供參考）"], before)

    def test_every_sim_customer_matches_service(self):
        for name in SIM:
            at = AppTest.from_file(APP, default_timeout=120)
            at.run()
            at.sidebar.selectbox[0].select(name).run()
            self.assertEqual(len(at.exception), 0, f"{name}: {[e.value for e in at.exception]}")
            want = service.build(profiling.SIM_INVESTORS[name], with_oos=False)
            m = _metrics(at)
            self.assertEqual(m["風險類型"], want["profile"]["type"])
            self.assertEqual(m["風險趨避係數 A"], f"{want['profile']['A']:.1f}")
            self.assertEqual(m["組合年化波動"], f"{want['alloc']['vol'] * 100:.1f}%")

    def test_red_flag_customer_shows_error(self):
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        at.sidebar.selectbox[0].select("張小姐（30 歲，3 年內要買房）").run()
        self.assertTrue(any("紅燈" in e.value for e in at.error))

    def test_changing_answer_changes_A(self):
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        at.sidebar.selectbox[0].select("陳先生（35 歲，上班族）").run()          # 預設客戶王阿姨本來就最保守，改了沒變化
        before = _metrics(at)["風險趨避係數 A"]
        # 把陳先生的「能接受下跌多少」改成最保守
        sel = [s for s in at.selectbox if s.label.startswith("P1-6")][0]
        sel.select("幾乎不能忍受虧損").run()
        self.assertEqual(len(at.exception), 0)
        self.assertNotEqual(_metrics(at)["風險趨避係數 A"], before)

    def test_switching_method_changes_allocation(self):
        at = AppTest.from_file(APP, default_timeout=120)
        at.run()
        at.sidebar.selectbox[0].select("林同學（22 歲，大學生）").run()
        d = _metrics(at)["預期年報酬（僅供參考）"]
        at.sidebar.radio[0].set_value("S").run()
        self.assertEqual(len(at.exception), 0)
        self.assertNotEqual(_metrics(at)["預期年報酬（僅供參考）"], d)

    def test_save_audit_button(self):
        import tempfile
        orig = config.AUDIT_DIR
        with tempfile.TemporaryDirectory() as d:
            config.AUDIT_DIR = Path(d)
            try:
                at = AppTest.from_file(APP, default_timeout=120)
                at.run()
                [b for b in at.button if "儲存" in b.label][0].click().run()
                self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
                files = list(Path(d).glob("*.json"))
                self.assertEqual(len(files), 1)
                self.assertEqual(json.loads(files[0].read_text(encoding="utf-8"))["模型版本"], config.MODEL_VERSION)
            finally:
                config.AUDIT_DIR = orig


if __name__ == "__main__":
    unittest.main()
