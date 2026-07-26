import os
import pickle
import re
import fitz
import docx
import pptx
import openpyxl
import csv
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = "./data"
DB_DIR = "./database"
DB_PATH = os.path.join(DB_DIR, "vector_db.pkl")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)

embedder = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


class UniversalDocumentLoader:
    @staticmethod
    def _chunk_text(text: str, max_words: int = 150, overlap: int = 30) -> list[str]:
        text = re.sub(r"\s+", " ", text).strip()
        words = text.split()
        if not words:
            return []

        chunks = []
        step = max_words - overlap
        for i in range(0, len(words), step):
            chunk = " ".join(words[i: i + max_words])
            if len(chunk.split()) >= 10:
                chunks.append(chunk)
        return chunks

    @classmethod
    def load_file(cls, file_path: str) -> list[dict]:
        ext = os.path.splitext(file_path)[1].lower()
        chunks_with_metadata = []

        try:
            if ext == ".pdf":
                doc = fitz.open(file_path)
                for page_num, page in enumerate(doc, 1):
                    text = page.get_text()
                    for chunk in cls._chunk_text(text):
                        chunks_with_metadata.append({
                            "text": chunk,
                            "source": os.path.basename(file_path),
                            "section": f"Страница {page_num}"
                        })

            elif ext == ".docx":
                doc = docx.Document(file_path)
                full_text = "\n".join(
                    [p.text for p in doc.paragraphs if p.text.strip()])
                for chunk in cls._chunk_text(full_text):
                    chunks_with_metadata.append({
                        "text": chunk,
                        "source": os.path.basename(file_path),
                        "section": "Документ Word"
                    })

            elif ext == ".pptx":
                prs = pptx.Presentation(file_path)
                for idx, slide in enumerate(prs.slides, 1):
                    slide_text = []
                    for shape in slide.shapes:
                        if hasattr(shape, "text"):
                            slide_text.append(shape.text)
                    combined = " ".join(slide_text)
                    for chunk in cls._chunk_text(combined):
                        chunks_with_metadata.append({
                            "text": chunk,
                            "source": os.path.basename(file_path),
                            "section": f"Слайд {idx}"
                        })

            elif ext in [".xlsx", ".xls"]:
                wb = openpyxl.load_workbook(file_path, data_only=True)
                for sheet in wb.sheetnames:
                    ws = wb[sheet]
                    rows = list(ws.iter_rows(values_only=True))
                    if not rows:
                        continue
                    headers = [
                        str(h) if h is not None else "" for h in rows[0]]
                    sheet_rows = []
                    for idx, row in enumerate(rows[1:], 1):
                        row_str = ", ".join(
                            [f"{h}: {v}" for h, v in zip(headers, row) if v is not None])
                        if row_str:
                            sheet_rows.append(f"Запись №{idx}: {row_str}")

                    full_sheet_text = "\n".join(sheet_rows)
                    for chunk in cls._chunk_text(full_sheet_text, max_words=200):
                        chunks_with_metadata.append({
                            "text": chunk,
                            "source": os.path.basename(file_path),
                            "section": f"Лист '{sheet}'"
                        })

            elif ext == ".csv":
                rows_as_text = []
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    reader = csv.reader(f)
                    headers = next(reader, None)
                    for idx, row in enumerate(reader, 1):
                        if headers:
                            row_str = ", ".join(
                                [f"{h}: {v}" for h, v in zip(headers, row) if v.strip()])
                        else:
                            row_str = ", ".join([v for v in row if v.strip()])
                        if row_str:
                            rows_as_text.append(f"Запись №{idx}: {row_str}")

                full_csv_text = "\n".join(rows_as_text)
                for chunk in cls._chunk_text(full_csv_text, max_words=200):
                    chunks_with_metadata.append({
                        "text": chunk,
                        "source": os.path.basename(file_path),
                        "section": "Таблица CSV"
                    })

            elif ext == ".txt":
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                for chunk in cls._chunk_text(text):
                    chunks_with_metadata.append({
                        "text": chunk,
                        "source": os.path.basename(file_path),
                        "section": "Текстовый файл"
                    })

        except Exception as e:
            print(f"Ошибка при обработке файла {file_path}: {e}")

        return chunks_with_metadata


def main():
    print("Индексация файлов из папки ./data...")
    all_chunks = []

    for root, _, files in os.walk(DATA_DIR):
        for file in files:
            file_path = os.path.join(root, file)
            print(f"  -> Обработка: {file}")
            chunks = UniversalDocumentLoader.load_file(file_path)
            all_chunks.extend(chunks)

    if not all_chunks:
        print("Внимание: В папке ./data не найдено подходящих документов!")
        return

    print(f"Всего создано чанков: {len(all_chunks)}")
    print("Генерация векторных эмбеддингов...")

    texts = [item["text"] for item in all_chunks]
    embeddings = embedder.encode(
        texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    normalized_embeddings = embeddings / norms

    database = {
        "metadata": all_chunks,
        "vectors": normalized_embeddings
    }

    with open(DB_PATH, "wb") as f:
        pickle.dump(database, f)

    print(f"База данных успешно сохранена в {DB_PATH}!")


if __name__ == "__main__":
    main()
