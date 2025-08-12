from vector_store import get_vector_store
from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
import config

def main():
    vectorstore = get_vector_store()
    llm = config.llm  # Use the LLM from config

    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    compressor = LLMChainExtractor.from_llm(llm)
    compression_retriever = ContextualCompressionRetriever(
        base_retriever=base_retriever,
        base_compressor=compressor
    )

    # Query the retriever
    query = "What is photosynthesis?"
    compressed_results = compression_retriever.invoke(query)

    for i, doc in enumerate(compressed_results):
        print(f"\n--- Result {i+1} ---")
        print(doc.page_content)
    


if __name__ == "__main__":
    main()