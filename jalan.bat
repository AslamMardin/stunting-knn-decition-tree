@echo off
cd /d %~dp0

call plugin\Scripts\activate
python app.py

pause
