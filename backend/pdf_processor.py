import pymupdf as fitz


def extract_pages_from_pdf(pdf_bytes: bytes):

    pages = []

    tessdata = r"C:\Program Files\Tesseract-OCR\tessdata"

    with fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        for page_number, page in enumerate(document, start=1):

            page_text = page.get_text().strip()

            if not page_text:

                text_page = page.get_textpage_ocr(
                    language="eng",
                    dpi=300,
                    full=True,
                    tessdata=tessdata
                )

                page_text = page.get_text(
                    textpage=text_page
                ).strip()

            if page_text:

                pages.append({
                    "page_number": page_number,
                    "text": page_text
                })

    return pages