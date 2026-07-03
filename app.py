import streamlit as st
import chromadb
from dotenv import load_dotenv
from google import genai

# --- 1. SET UP THE WEB PAGE ---
st.title("🛍️ AI Amazon Shopping Assistant")
st.write("Welcome! Tell me what you need, and I'll search the warehouse for you.")

# --- 2. WAKE UP THE SYSTEMS (Behind the scenes) ---
load_dotenv()
ai_client = genai.Client()

# Connect to the ChromaDB database you built earlier
db_client = chromadb.PersistentClient(path="./chroma_db")
collection = db_client.get_collection(name="amazon_inventory")

# --- 3. THE SEARCH BOX (Upgraded to a Form) ---
# Wrapping the input in a form stops it from running accidentally
with st.form(key="search_form"):
    user_query = st.text_input("What kind of product are you looking for?")
    # This button is what actually triggers the code now
    submit_button = st.form_submit_button(label="Search the Warehouse")

# --- 4. THE MAGIC BUTTON ---
# We now check if the button was clicked AND if the user actually typed something
if submit_button and user_query:
    with st.spinner("Searching the warehouse..."):
        
        # A. Translate English to Math
        response = ai_client.models.embed_content(
            model="gemini-embedding-001",
            contents=user_query
        )
        query_embedding = response.embeddings[0].values

        # B. Radar Sweep the Database
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=1
        )
        retrieved_product = results['documents'][0][0]

        # C. Inject Context into Gemini
        custom_prompt = f"""
        You are a highly helpful and friendly Amazon retail assistant. 
        The user asked this question: "{user_query}"

        I have searched the warehouse and found this exact product:
        {retrieved_product}

        Please read the product details and answer the user's question. 
        Tell them why this product fits what they are looking for. Keep it natural!
        """

        final_response = ai_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=custom_prompt
        )

        # D. Display the final answer on the website
        st.divider() 
        st.markdown(final_response.text)