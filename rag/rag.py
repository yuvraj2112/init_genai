from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings, StorageContext
from llama_index.embeddings.langchain import LangchainEmbedding
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from llama_index.llms.gemini import Gemini, Gemini
import os

api_key = os.environ.get('GEMINI_API_KEY', None)

documents = SimpleDirectoryReader("./tmp").load_data()

embed_model = LangchainEmbedding(HuggingFaceBgeEmbeddings(model_name="all-MiniLM-L6-v2"))

qdrant = QdrantClient(host="localhost", port=6333)
vector_store = QdrantVectorStore(client=qdrant, collection_name="rag_docs")

storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(
  documents,
  storage_context=storage_context,
  embed_model=embed_model
)

Settings.llm = Gemini(api_key=api_key) if api_key else None
query_engine = index.as_query_engine()
response = query_engine.query("What is milk?")
print(response)

response = query_engine.query("What is the color of this item?")
print(response)

response = query_engine.query("Is it edible?")
print(response)
