from openai import embeddings
from sympy.sets.sets import simplify_intersection

md5_path = "./md5.text"

collection_name= 'rag'
persist_directory= './chroma_db'
chunk_size = 1000
chunk_overlap =100
separators = ["\n\n","\n",".","!","?","。","！","？"," ",""]
max_split_char_number = 1000

simplify_threshold = 2

embedding_model_name = "text-embedding-v4"
chat_model_name = "qwen3-max"

session_config = {
        "configurable":{
            "session_id":"user_001"
        }
    }
