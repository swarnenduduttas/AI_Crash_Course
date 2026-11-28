import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from groq import Groq

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY=os.getenv("GROQ_API_KEY")

q_client = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
)

print("Connected to Qdrant!")

COLLECTION_NAME = "knowledge_base"
EMBEDDING_SIZE = 384 # as miniLLM model is used which created embedding for 384 size

#Delete colletion if already exists
if q_client.collection_exists(COLLECTION_NAME):
    print(f"""Deleting already existing collection : {COLLECTION_NAME}""")
    q_client.delete_collection(COLLECTION_NAME)

#Create collection
q_client.create_collection(
    collection_name = COLLECTION_NAME,
    vectors_config = VectorParams(
        size = EMBEDDING_SIZE,
        distance = Distance.COSINE 
    )
)    

# Load the knowledge

with open("knowledge.txt", "r", encoding="utf-8") as f:
    documents = [
        line.strip()
        for line in f
        if line.strip()
    ]
#["line1", "line2"...."line n"]
print(f"Loaded {len(documents)} documents")    

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model ready")

embeddings = model.encode(documents)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size : {len(embeddings[0])}")


############
#Create qdrant points
############

points = []

for i, embedding in enumerate(embeddings):
    point = PointStruct(
        id = i+1,
        vector = embedding.tolist(),
        payload = {
            "text":documents[i]
        }
    )
    points.append(point)

 #############
 # Upload to Qdrant db
 # ################

q_client.upsert(
    collection_name = COLLECTION_NAME,
    points = points
)   

###########
# Search in Qdrant DB
###########

def search(query, top_k=3):
    query_vector = model.encode(query) # need to convert query to vector as well

    results = q_client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        with_payload = True,
    ).points

    return results

# ############
# Perform search
# ############

query = "How soon can I join another company?"

results = search(query, top_k=3)

for result in results:
    print(f"Score: {result.score}")
    print(result.payload["text"])

############
# Connect to GROQ LLM
# ###########
groq_api_key=os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=groq_api_key)
groq_model="openai/gpt-oss-20b" 

##########
# Ask LLM
###########

def ask_llm(question, context):

    sys_prompt=f"""answer in one line only. Answer only based on this context. do not hallucinate. Context: {context}. Do not invent information or assume on your own"""
    system_message={
        "role": "system",
        "content": sys_prompt

    }
    message={
        "role": "user",
        "content": question
    }
    messages=[system_message, message]
    response=groq_client.chat.completions.create(model=groq_model, messages=messages)
    answer=response.choices[0].message.content
    return answer

#########
# Complete RAG pipeline
#########

context = "\n".join(
    result.payload["text"]
    for result in results
)

answer = ask_llm(query, context)

print(f"Final Answer: {answer}")