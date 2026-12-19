class HybridRAG:
    def __init__(self, ensemble_retriever, compressor):
        self.retriever = ensemble_retriever
        self.compressor = compressor

    def answer(self, query, llm):
        raw_docs = self.retriever.invoke(query)
        context_texts = [doc.page_content for doc in raw_docs if hasattr(doc, 'page_content')]
        if context_texts:
            compressed_context = self.compressor.compress(query, context_texts)
        else:
            compressed_context = "No relevant agricultural reference documents discovered."

        messages = [
            {"role": "system", "content": "You are an expert AI agricultural research assistant. Answer the question accurately using the Context. If it cannot be verified, say 'I do not have enough information'."},
            {"role": "user", "content": f"Context:\n{compressed_context}\n\nQuestion: {query}"}
        ]
        final_answer = llm(messages, temperature=0.1, do_sample=False)
        return final_answer, compressed_context
