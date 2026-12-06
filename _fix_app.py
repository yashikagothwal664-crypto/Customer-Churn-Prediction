import pathlib, re

p = pathlib.Path(r'c:\Users\ASUS\OneDrive\Desktop\Customer-Churn-Prediction\app\streamlit_app.py')
txt = p.read_text(encoding='utf-8')

# Fix 1: escaped triple-quotes at top of file (from heredoc mangling)
txt = txt.replace('\\"\\"\\"', '"""')

# Fix 2: broken emoji -- quoted-printable artifacts
txt = txt.replace('=F0=9F=93=A1', '\U0001f4e1')  # satellite
txt = txt.replace('=E2=8F=B3', '\u23f3')           # hourglass
txt = txt.replace('=E2=9C=85', '\u2705')           # check mark

# Fix 3: Python 3.10+ union hint  pd.DataFrame | None  -> Optional[pd.DataFrame]
txt = txt.replace(
    'def load_raw_data() -> pd.DataFrame | None:',
    'def load_raw_data():  # returns Optional[pd.DataFrame]'
)

# Fix 4: inplace=True deprecation in load_raw_data
txt = txt.replace(
    'df.dropna(subset=["TotalCharges"], inplace=True)',
    'df = df.dropna(subset=["TotalCharges"])'
)

# Fix 5: available_models uses list[str] -- fine in 3.9+ but add safety
# (no change needed; list[str] works in Python 3.9+)

p.write_text(txt, encoding='utf-8')
print('Done. Length:', len(txt))

# Quick sanity check
import ast
try:
    ast.parse(txt)
    print('Syntax OK')
except SyntaxError as e:
    print('Syntax ERROR:', e)
