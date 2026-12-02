import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue, MatchAny, PayloadSchemaType
from sentence_transformers import SentenceTransformer
from groq import Groq
import json

load_dotenv()


QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY=os.getenv("GROQ_API_KEY")

q_client = QdrantClient(
    url = QDRANT_URL,
    api_key = QDRANT_API_KEY
)

print("Connected to Qdrant!")

COLLECTION_NAME = "knowledge_filter"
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

print(f"Create collection:{COLLECTION_NAME}")

#############
# Create index on field
###########
q_client.create_payload_index(
    collection_name = COLLECTION_NAME,
    field_name="category",
    field_schema=PayloadSchemaType.KEYWORD
)

############
#load knowledge
############
with open("knowledge.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

#########
# Create embedding
# #############

print("Loading embedding model..")
model = SentenceTransformer("all-MiniLM-L6-v2") #384

texts = [document["text"] for document in documents]

embeddings = model.encode(texts)

##########
# Create qdrant point
##########

points = []

for i, embedding in enumerate(embeddings):
    point = PointStruct(
        id = i+1,
        vector = embedding.tolist(),
        payload = documents[i]
    )
    points.append(point)

###########
# Upload point to qdrant
# #########


q_client.upsert(
    collection_name = COLLECTION_NAME,
    points = points
)

##############
# Search in QDrant DB
##############

def search_with_filter(query, query_filter=None, top_k=3):
    query_vector = model.encode(query) # need to convert query to vector as well

    results = q_client.query_points(
        collection_name = COLLECTION_NAME,
        query = query_vector,
        limit = top_k,
        query_filter = query_filter
    ).points

    return results

############
# Create qdrant filter
############

reimbursemt_filter = Filter(
    must = [
        FieldCondition(
            key = "category", # The field name in the payload
            match = MatchValue(value = "reimbursement") # The value to match
        )
        # Can add more conditions here if needed, to match multiple categories
    ]
)

leave_filter = Filter(
    must = [
        FieldCondition(
            key = "category",
            match = MatchValue(value = "leave")
        )
    ]
)

################
# Test seatrch with filter
################

query = "what the work from home benifits for employees?"

results = search_with_filter(query, reimbursemt_filter, top_k=3)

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