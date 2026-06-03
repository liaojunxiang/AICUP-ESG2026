import os
import fitz  # pymupdf

pdf_dir = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\output\page_pdfs"
output_dir = r"C:\Users\liaojunxiang\Desktop\ESG_AICUP2026\output\page_pngs"
os.makedirs(output_dir, exist_ok=True)

pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith(".pdf")]
print(f"共找到 {len(pdf_files)} 個 PDF 檔案")

for idx, pdf_filename in enumerate(sorted(pdf_files), 1):
    pdf_path = os.path.join(pdf_dir, pdf_filename)
    base_name = os.path.splitext(pdf_filename)[0]

    try:
        doc = fitz.open(pdf_path)

        for page_num in range(len(doc)):
            page = doc[page_num]
            pix = page.get_pixmap(dpi=200)
            output_filename = f"{base_name.replace('_pages', '')}_{page_num + 1}.png"
            output_path = os.path.join(output_dir, output_filename)
            pix.save(output_path)

        print(f"[{idx}/{len(pdf_files)}] {pdf_filename} -> {len(doc)} 張完成")
        doc.close()

    except Exception as e:
        print(f"[錯誤] {pdf_filename}: {e}")

print("全部轉換完成！")