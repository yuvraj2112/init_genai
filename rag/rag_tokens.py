from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings, StorageContext
from llama_index.embeddings.langchain import LangchainEmbedding
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_community.embeddings import HuggingFaceBgeEmbeddings 
from llama_index.llms.gemini import Gemini, Gemini
from textwrap import dedent
import google.generativeai as genai
import google.generativeai.generative_models as genaimodels
import sys
import os

api_key = os.environ.get('GEMINI_API_KEY', None)

documents = SimpleDirectoryReader("./tmp").load_data()

embed_model = LangchainEmbedding(HuggingFaceBgeEmbeddings(model_name="all-MiniLM-L6-v2"))

qdrant = QdrantClient(host="localhost", port=6333)
vector_store = QdrantVectorStore(client=qdrant, collection_name="rag_docs_chunk")

storage_context = StorageContext.from_defaults(vector_store=vector_store)

# Splits docs into 200-token chunks with 50-token overlap
parser = SimpleNodeParser.from_defaults(chunk_size=200, chunk_overlap=50)
nodes = parser.get_nodes_from_documents(documents)

index = VectorStoreIndex(nodes, storage_context=storage_context, embed_model=embed_model)
retreiver = index.as_retriever(similarity_top_k=3)

question = "Health benefits of turmeric?"
retreived_nodes = retreiver.retrieve(question)

print ("=======Nodes retreived=========")
for i, node in enumerate(retreived_nodes):
  print(f"--- Chunk {i} ---")
  print(f"(Score: {node.score})")
  print(node)

if (api_key is None):
  print ("Cannot run gemini workflows. API Key not set")
  sys.exit()

# Both retrieve top-k relevant chunks, then passes only those to the LLM

# =======Self pompt building section=========
def build_prompt(question, nodes):
  context_text = "\n\n".join(
    [f"Chunk{i+1}:\n{chunk.get_content()}" for i, chunk in enumerate(nodes)]
  )
  return dedent(f"""
  You are an expert assistant. Use only the provided context to answer the question.
  If the answer is not found in the context, say "I don't know."

  Context:
  {context_text}

  Question:
  {question}

  Answer:
  """)

genai.configure(api_key=api_key)
prompt = build_prompt(question, retreived_nodes)

model = genaimodels.GenerativeModel()
response = model.generate_content(prompt)
print("\n--- Final Answer ---")
print(response)
# =======Self pompt building section=========

# =======Auto pompt section=========
Settings.llm = Gemini(api_key=api_key) # None
query_engine = index.as_query_engine()
response = query_engine.query("Health benefits of turmeric?")
print(response)
# =======Auto pompt section=========