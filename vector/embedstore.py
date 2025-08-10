from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import numpy as np
import uuid

docs = [
  "Apple is a fruit",
  "Dogs are loyal animals",
  "SpaceX launches rockets",
  "Oranges are citrus",
  "Cats are independent"
]

client = QdrantClient(host="localhost", port=6333)

client.recreate_collection(
  collection_name="embeddings",
  vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)

embed_model = SentenceTransformer("all-MiniLM-L6-v2")  # ~384-dim embeddings
def get_embedding(txt):
  return embed_model.encode(txt)

points = []
for i, txt in enumerate(docs):
  emb = get_embedding(txt)
  points.append(PointStruct(id=str(uuid.uuid4()), vector=emb, payload={"text": txt}))

client.upsert(collection_name="embeddings", points=points)
print("Stored docs")


query = get_embedding("Tell me about rockets")
hits = client.search(
  collection_name="embeddings",
  query_vector=query,
  limit=2
)
for hit in hits:
  print(hit.payload["text"], "Score: ", hit.score)