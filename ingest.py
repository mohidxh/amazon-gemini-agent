import os
import pandas as pd
import chromadb
from dotenv import load_dotenv
from google import genai

def ingest_data():
    # 1. Load your secret API keys from the .env file
    load_dotenv()
    
    # 2. Wake up the Gemini AI client
    ai_client = genai.Client()
    
    # 3. Open (or create) your local ChromaDB database folder
    db_client = chromadb.PersistentClient(path="./chroma_db")  #persistent storage, not in ram, hard drive.
    collection = db_client.get_or_create_collection(name="amazon_inventory")
    
    # 4. Check if the train.csv file actually exists in your folder
    csv_path = r"E:\Chrome downloads\archive\dataset\train.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Could not find '{csv_path}' in your project folder.")
        return

    print("Reading your dataset...")
    # Load the CSV file. We use .head(20) to look at just the first 20 products 
    # so it runs super fast while you are testing!
    df = pd.read_csv(csv_path).head(20)
    
    print(f"Starting factory line for {len(df)} products...")
    
    # 5. START THE LOOP: Look at every product row one by one
    for index, row in df.iterrows():
        
        # Pull out the text from your exact CSV column headers
        title = str(row.get('TITLE', 'Unknown Product'))
        description = str(row.get('DESCRIPTION', 'No description available.'))
        bullet_points = str(row.get('BULLET_POINTS', ''))
        
        # Glue the columns together into a single text paragraph for the AI
        combined_text = f"Title: {title}\nFeatures: {bullet_points}\nDescription: {description}"
        
        # Ask Gemini to turn this paragraph into mathematical coordinates (embeddings)
        response = ai_client.models.embed_content(
            model="gemini-embedding-001",
            contents=combined_text
        )
        product_vector = response.embeddings[0].values
        
        # Drop the text, the coordinates, and the title into your ChromaDB warehouse
        collection.add(
            ids=[f"prod_{index}"],
            embeddings=[product_vector],
            documents=[combined_text],
            metadatas=[{"title": title}]
        )
        
        # Print a progress update to the terminal so you know it's working
        print(f"[{index + 1}/{len(df)}] Successfully saved: {title[:30]}...")

    print("\n🎉 Data ingestion complete! Your vector database is ready.")

# This line just tells Python to automatically run the function when you press start
if __name__ == "__main__":
    ingest_data()