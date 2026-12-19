from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS

class CustomEnsembleRetriever:
    def __init__(self, retrievers, weights=[0.5, 0.5]):
        self.retrievers = retrievers
        self.weights = weights

    def invoke(self, query):
        all_docs = list()
        for retriever in self.retrievers:
            docs = retriever.invoke(query)
            all_docs.extend(docs)

        unique_docs = list()
        seen = set()
        for doc in all_docs:
            if doc.page_content not in seen:
                unique_docs.append(doc)
                seen.add(doc.page_content)
        return unique_docs

def build_ensemble_retriever(chunks, embedding_model):
    vectorstore = FAISS.from_documents(chunks, embedding_model)
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3
    return CustomEnsembleRetriever(retrievers=[bm25_retriever, vector_retriever])
