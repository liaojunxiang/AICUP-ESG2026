import os

pdf_dir = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\output\page_pdfs"

# 取得資料夾內所有 PDF 的編號
existing = set()
for f in os.listdir(pdf_dir):
    if f.endswith("_pages.pdf"):
        num = f.replace("_pages.pdf", "")
        if num.isdigit():
            existing.add(int(num))

# 期望範圍 11001 ~ 12000
expected = set(range(11001, 12001))

# 找出缺少的
missing = sorted(expected - existing)

if missing:
    print(f"共缺少 {len(missing)} 筆：")
    for m in missing:
        print(f"  {m}_pages.pdf")
else:
    print("11001 ~ 12000 全部都有，沒有缺少！")