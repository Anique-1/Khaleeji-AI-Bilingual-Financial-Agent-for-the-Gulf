import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, BitsAndBytesConfig
from tavily import TavilyClient
import asyncio
from threading import Thread
import json

# --- CONFIGURATION ---
MODEL_ID = "anique-1/khaleeji-qwen2.5-7b-finllm"
HF_TOKEN = os.getenv("HF_TOKEN")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

app = FastAPI(title="Khaleeji AI Agent Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

tavily = TavilyClient(api_key=TAVILY_API_KEY)

print(f"[*] Loading Khaleeji-FinLLM from {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN, trust_remote_code=True)

# 🛠️ 4-BIT QUANTIZATION FOR NVIDIA T4 GPU
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map="auto",
    token=HF_TOKEN,
    trust_remote_code=True
)

class ChatRequest(BaseModel):
    message: str
    history: List[Dict[str, str]] = []

def is_arabic(text: str) -> bool:
    return any('\u0600' <= c <= '\u06FF' for c in text)

async def search_tavily(query: str):
    print(f"[*] Searching Tavily for: {query}")
    search_query = f"{query} Gulf finance Saudi UAE news"
    try:
        response = await asyncio.to_thread(tavily.search, query=search_query, search_depth="advanced", max_results=3)
        context = ""
        sources = []
        for result in response['results']:
            context += f"\nSource: {result['url']}\nContent: {result['content']}\n"
            sources.append(result['url'])
        return context, sources
    except Exception as e:
        print(f"[!] Tavily Error: {e}")
        return "No real-time data available.", []

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    user_msg = request.message
    lang = "Arabic" if is_arabic(user_msg) else "English"
    
    context, sources = await search_tavily(user_msg)
    
    if lang == "Arabic":
        system_prompt = f"أنت خبير مالي وقانوني متميز لمنطقة الخليج (Khaleeji AI). أجب باللغة العربية فقط.\nسياق البحث:\n{context}"
    else:
        system_prompt = f"You are Khaleeji AI, a premium financial expert for the Gulf. Answer in English only.\nSearch Context:\n{context}"
    
    messages = [{"role": "system", "content": system_prompt}]
    for turn in request.history:
        messages.append(turn)
    messages.append({"role": "user", "content": user_msg})
    
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([input_text], return_tensors="pt").to(model.device)
    
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    generation_kwargs = dict(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        streamer=streamer,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id
    )
    
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()
    
    async def generate_stream():
        yield json.dumps({"sources": sources}) + "\n"
        yield json.dumps({"token": " "}) + "\n" # Thinking indicator
        
        def get_next_token():
            try:
                return next(streamer)
            except StopIteration:
                return None

        while True:
            try:
                new_text = await asyncio.to_thread(get_next_token)
                if new_text is None:
                    break
                if new_text:
                    yield json.dumps({"token": new_text}) + "\n"
            except Exception as e:
                print(f"[!] Stream Error: {e}")
                break

    return StreamingResponse(generate_stream(), media_type="text/event-stream")
