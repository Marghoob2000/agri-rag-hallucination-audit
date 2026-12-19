import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader

def load_documents(path):
    docs = list()
    if not os.path.exists(path):
        print(f"[Warning] Path {path} does not exist.")
        return docs
    for root, _, files in os.walk(path):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                if file.endswith(".txt"):
                    try:
                        loader = TextLoader(file_path, encoding='utf-8')
                        docs.extend(loader.load())
                    except Exception:
                        loader = TextLoader(file_path, encoding='latin-1')
                        docs.extend(loader.load())
                elif file.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                    docs.extend(loader.load())
            except Exception as e:
                print(f"Skipping {file_path} due to parsing anomaly: {e}")
                continue
    return docs
