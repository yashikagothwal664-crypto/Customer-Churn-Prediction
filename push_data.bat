@echo off
cd /d "c:\Users\ASUS\OneDrive\Desktop\Customer-Churn-Prediction"
git add data/raw/Telco-Customer-Churn.txt app/streamlit_app.py > push_data_out.txt 2>&1
git commit -m "Add dataset and updated Streamlit app with auto-train on startup" >> push_data_out.txt 2>&1
git push origin main >> push_data_out.txt 2>&1
echo DONE >> push_data_out.txt
