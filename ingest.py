import os
import re
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Define the core studio albums.
CORE_ALBUMS = {
    "TaylorSwift",
    "Fearless",
    "SpeakNow",
    "Red",
    "1989",
    "Reputation",
    "Lover",
    "Folklore",
    "Evermore",
    "Midnights",
    "THETORTUREDPOETSDEPARTMENT" 
}

def clean_name(name):
    return name.replace(".txt", "").replace("_", " ").strip()

def clean_genius_lyrics(text):
    """Cleans structural artifacts left behind by Genius scraping."""
    # Remove header
    text = re.sub(r'.*?Contributors.*?Lyrics', '', text, flags=re.IGNORECASE)
    # Strip recommendations
    text = text.replace("You might also like", "")
    # Remove footer
    text = re.sub(r'\d+Embed\s*$', '', text, flags=re.IGNORECASE)
    return text.strip()

def load_and_chunk_core_lyrics(base_folder_path):
    print("Crawling core album folders...")
    documents = []
    
    for root, dirs, files in os.walk(base_folder_path):
        album_folder = os.path.basename(root)
        
        if album_folder not in CORE_ALBUMS:
            continue
            
        for file in files:
            if file.endswith(".txt"):
                album_name = clean_name(album_folder)
                track_name = clean_name(file)
                file_path = os.path.join(root, file)
                
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        raw_lyrics = f.read()
                except UnicodeDecodeError:
                    with open(file_path, 'r', encoding='latin-1') as f:
                        raw_lyrics = f.read()
                
                cleaned_lyrics = clean_genius_lyrics(raw_lyrics)
                stanzas = [s.strip() for s in cleaned_lyrics.split('\n\n') if s.strip()]
                
                for stanza_num, stanza in enumerate(stanzas):
                    if not stanza or len(stanza) < 10:
                        continue
                        
                    # Metadata for retrieval/filtering
                    metadata = {
                        "album": album_name,
                        "track": track_name,
                        "stanza_index": stanza_num,
                        "source": f"{track_name} ({album_name})"
                    }
                    
                    # Contextual Chunking: Prepend context to the text for better vector alignment
                    enriched_text = f"Album: {album_name}\nTrack: {track_name}\nLyrics:\n{stanza}"
                    
                    doc = Document(page_content=enriched_text, metadata=metadata)
                    documents.append(doc)
                    
    print(f"Ingestion Complete! Total core stanzas indexed: {len(documents)}")
    return documents

def build_vector_store():
    albums_dir = "./data/Albums"
    
    if not os.path.exists(albums_dir):
        print(f"Error: Could not find directory at {albums_dir}.")
        return
        
    chunks = load_and_chunk_core_lyrics(albums_dir)
    
    print("\nInitializing all-MiniLM-L6-v2 embeddings on CPU...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    print("Embedding core stanzas and saving to local ChromaDB...")
    db_directory = "./chroma_db"
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_directory
    )
    
    print(f"\nDatabase built successfully and persisted at {db_directory}!")

if __name__ == "__main__":
    build_vector_store()