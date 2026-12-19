class HybridRAG:
    def __init__(self, ensemble_retriever, compressor):
        self.retriever = ensemble_retriever
        self.compressor = compressor

    def answer(self, query, llm):
        raw_docs = self.retriever.invoke(query)
        context_texts = [doc.page_content for doc in raw_docs if hasattr(doc, 'page_content')]
        compressed_context = self.compressor.compress(query, context_texts) if context_texts else "No context found."
        messages = [
            {"role": "system", "content": "You are an AI research assistant. Answer accurately based on Context."},
            {"role": "user", "content": f"Context:\n{compressed_context}\n\nQuestion: {query}"}
        ]
        return llm(messages, do_sample=False), compressed_context
