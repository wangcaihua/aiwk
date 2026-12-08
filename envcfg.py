import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

base_url = os.getenv("BASE_URL")
api_key = os.getenv("API_KEY")

llm_model = os.getenv("LLM_MODEL")

embed_model = os.getenv("EMBED_MODEL")
embed_dims = int(os.getenv("EMBED_DIMS"))

img_model = os.getenv("IMG_MODEL")
tts_model = os.getenv("TTS_MODEL")
