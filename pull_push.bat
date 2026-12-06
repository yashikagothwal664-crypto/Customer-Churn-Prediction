@echo off
cd /d "c:\Users\ASUS\OneDrive\Desktop\Customer-Churn-Prediction"
git pull origin main --rebase > pull_push_out.txt 2>&1
git push origin main >> pull_push_out.txt 2>&1
echo DONE >> pull_push_out.txt
