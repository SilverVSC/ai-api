from fastapi import FastAPI
from langchain_community.document_loaders import TextLoader
from groq import Groq
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
import os

load_dotenv()
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Load document once when server starts
loader = TextLoader("knowledge.txt")
document = loader.load()
content = document[0].page_content

@app.get("/")
def home():
    return {"message": "Hello World!"}

@app.get("/chat")
def chat(message: str):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": message}
        ]
    )
    reply = response.choices[0].message.content
    return {"reply": reply}

@app.get("/ask")
def ask_document(question: str):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": f"Answer using this document only:\n{content}"},
            {"role": "user", "content": question}
        ]
    )
    reply = response.choices[0].message.content
    return {"reply": reply}