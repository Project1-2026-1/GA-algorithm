#!/usr/bin/env bash
# Chạy giao diện trên Linux/macOS: tạo .venv (lần đầu), cài thư viện, mở trình duyệt.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -x .venv/bin/python ]; then
  echo "Tạo môi trường ảo .venv ..."
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt
# headless (trong .streamlit/config.toml) để Streamlit không dừng lại hỏi email lần đầu
( sleep 4; .venv/bin/python -m webbrowser -t http://localhost:8501 >/dev/null 2>&1 || true ) &
exec .venv/bin/python -m streamlit run app.py