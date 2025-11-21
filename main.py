"""Streamlit 入口脚本，支持直接 `python main.py` 启动服务。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")

try:
    from streamlit.web import bootstrap
except ModuleNotFoundError as exc:  # pragma: no cover
    raise RuntimeError("未安装 streamlit，请先执行 `pip install streamlit`") from exc


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    demo_app_path = root_dir / "app" / "demo_app.py"

    if not demo_app_path.exists():
        raise FileNotFoundError(f"未找到 Streamlit 脚本：{demo_app_path}")

    # 模拟 `streamlit run app/demo_app.py` 的行为
    sys.argv = ["streamlit", "run", str(demo_app_path), *sys.argv[1:]]
    bootstrap.run(str(demo_app_path), False, [], flag_options={})


if __name__ == "__main__":
    main()

