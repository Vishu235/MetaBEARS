@echo off
REM Launch the MetaBEARS live demo in the browser (http://localhost:8501)
cd /d "%~dp0.."
python -m streamlit run demo\app.py --server.headless false
