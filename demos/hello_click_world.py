from dotenv import load_dotenv
import os

load_dotenv()

print("environment loaded!")
print("key exists:", bool(os.getenv("OPENAI_API_KEY")))