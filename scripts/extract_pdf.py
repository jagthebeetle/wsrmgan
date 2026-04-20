import pypdf
import sys

def extract_text(pdf_path):
    with open(pdf_path, 'rb') as f:
        reader = pypdf.PdfReader(f)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

if __name__ == "__main__":
    if len(sys.argv) > 1:
        text = extract_text(sys.argv[1])
        with open("paper_text.txt", "w") as out_f:
            out_f.write(text)
        print("Text extracted successfully.")
    else:
        print("Please provide a PDF path.")
