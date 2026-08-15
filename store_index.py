import os
from pathlib import Path

from dotenv import load_dotenv

from src.services import DocumentIndexService

load_dotenv()


def parse_bool(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    service = DocumentIndexService(
        data_dir=base_dir / "data",
        collection_name=os.environ.get("COLLECTION_NAME", "medical-chatbot"),
        persist_directory=base_dir / "chroma_db",
        embedding_model_name=os.environ.get(
            "EMBEDDING_MODEL_NAME",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        enable_ocr=parse_bool(os.environ.get("ENABLE_OCR", "false")),
        tesseract_cmd=os.environ.get("TESSERACT_CMD") or None,
        poppler_path=os.environ.get("POPPLER_PATH") or None,
    )
    result = service.rebuild_index()
    print(
        f"Rebuilt Chroma collection '{result['collection_name']}' with "
        f"{result['documents']} pages, {result['chunks']} chunks, and "
        f"{result['vector_count']} stored vectors."
    )
