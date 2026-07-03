import os
from google import genai
import chromadb
from dotenv import load_dotenv


load_dotenv()

ai_client = genai.Client()

db_client = chromadb.PersistentClient(path="./chroma_db")
collection = db_client.get_collection(name="amazon_inventory")

user_query = input("what product are you looking for? ")

print("converting your query to numbers using gemini...embeddings")

response = ai_client.models.embed_content(
    model="gemini-embedding-001",
    contents=[user_query]
)

query_embedding = response.embeddings[0].values

print("searching the database for your query...")

results = collection.query(                         #.query, built in chromadb method, to search the database for the most relevant product based on the query embedding
    query_embeddings=[query_embedding],
    n_results=1
)

#print("Here is the most relevant product we found for you:")
#print(results['documents'][0][0])

#the above code is the R and A in RAG, 
# it takes the user query, converts it to an embedding, 
# and searches the database for the most relevant product based on that embedding. 
# The result is then printed to the console.
#below is the code for the G in RAG, which is the generative part of the RAG process.

retrieved_product = results['documents'][0][0]

print("generating a product description for you using gemini...")

custom_prompt = f"""
You are a highly helpful and friendly Amazon retail assistant. 
The user asked this question: "{user_query}"            

I have searched the warehouse and found this exact product:
{retrieved_product}

Please read the product details and answer the user's question. 
Tell them why this product fits what they are looking for. Keep it natural and conversational!
"""
# {} are used as placeholders for the variables user_query and retrieved_product, 
# which are inserted into the prompt using an f-string. This allows us to create a 
# custom prompt that includes the user's query and the retrieved product details.
final_response = ai_client.models.generate_content(
    model = "gemini-2.5-flash",
    contents= custom_prompt
)

print("Here is the product description we generated for you:/n")

print(final_response.text)