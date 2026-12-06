@echo off
set /p REPO_URL=Paste your group's GitHub repository URL: 
if not exist .git git init
git add .
git commit -m "Complete EZ Trading Agen Lab Assignment 3"
git tag -f v0.1-lab3
git branch -M main
git remote remove origin 2>nul
git remote add origin %REPO_URL%
git push -u origin main
git push origin v0.1-lab3
pause
