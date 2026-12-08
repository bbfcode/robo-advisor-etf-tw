"""
robo_core：理財機器人的共用核心（作業一到三與期末專案共用）。

    config      設定（資產、利率、上限、A 區間、檔案路徑）
    market      價格 → 報酬 → μ、Σ
    profiling   問卷計分 → 風險類型 → 風險趨避係數 A
    optimize    MVP、最大 Sharpe、效率前緣、效用最大化、A 的敏感度
    analytics   風險預算、歷史回測、績效指標、持股重疊與穿透式持股
    walkforward 樣本外回測（每年只用過去資料重新配置，隔年檢驗）

測試：在「02_我的程式碼」資料夾執行  python3 -m unittest discover -s robo_core/tests -t . -v
"""
from . import analytics, config, market, optimize, profiling, walkforward  # noqa: F401
