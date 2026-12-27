@echo off
REM Mo ung dung phat hien khuyet tat thep tren trinh duyet (http://localhost:8501)
cd /d "%~dp0"
python -m streamlit run app.py
pause
