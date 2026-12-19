class SeleComCompressor:
    def __init__(self, max_length=1200):
        self.max_length = max_length

    def compress(self, query, documents):
        compressed_context = ""
        for doc in documents:
            if len(compressed_context) + len(doc) < self.max_length:
                compressed_context += doc + "\n\n"
            else:
                remaining_space = self.max_length - len(compressed_context)
                compressed_context += doc[:remaining_space]
                break
        return compressed_context
