import os
import torch
from typing import Annotated, List, Union, TypedDict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities.google_serper import GoogleSerperAPIWrapper
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load API keys from .env
load_dotenv()

# --- 1. Configuration & Model Loading ---
# ... (rest of the imports)
BASE_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
LORA_LOCAL_DIR = "/root/gulf_llm_model/khaleeji-finllm-lora"

print(f"[INFO] Loading Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)

print(f"[INFO] Loading Model in bfloat16 (Optimized for MI300X)...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

# [TEMP DISABLE] Applying Fine-tuned LoRA Weights (Check if base model is more stable)
# print(f"[INFO] Applying Fine-tuned LoRA Weights...")
# model = PeftModel.from_pretrained(base_model, LORA_LOCAL_DIR)

from langchain_community.utilities import SerpAPIWrapper

# --- 2. Tool Definitions ---
# Tool 1: Tavily (General Search)
tavily_tool = TavilySearchResults(max_results=3)

# Tool 2: SerpApi (Matches user's ac8ece... key)
serp_search = SerpAPIWrapper(serpapi_api_key=os.getenv("SERPER_API_KEY"))

@tool
def hybrid_search(query: str):
    """
    Search the web for real-time GCC financial data, tax rates, news, and 2026 information.
    Automatically uses the best available search engine.
    """
    # Try Google (SerpApi) first
    try:
        print(f"[DEBUG] Trying SerpApi for: {query}")
        return serp_search.run(query)
    except Exception as e:
        print(f"[DEBUG] SerpApi failed: {e}. Falling back to Tavily.")
        # Try Tavily as fallback
        try:
            return tavily_tool.invoke({"query": query})
        except Exception as e2:
            return f"Search failed: {e2}"

tools = [hybrid_search]
tool_node = ToolNode(tools)

# --- 3. Agent Logic & Prompting ---
def call_model(state):
    messages = state['messages']
    
    # SYSTEM PROMPT: Enforcing Scope, Language, and Tool Use
    system_prompt = (
        "You are Khaleeji AI Agent, a premium financial expert for the Gulf (GCC) region. "
        "\n\nSTRICT OPERATIONAL RULES:"
        "\n1. TOOLS: You MUST use 'hybrid_search' for any questions about current news, taxes, 2026 dates, or market rates."
        "\n2. FORMAT: You MUST output: Thought: I need to search for... followed by Action: hybrid_search(query)"
        "\n3. SCOPE: Only answer Banking, Finance, and GCC Tax questions."
        "\n4. LANGUAGE: If the user speaks English, you MUST respond in English. If the user speaks Arabic, you MUST respond in Arabic."
    )
    
    # MANUAL ChatML Formatting (Bypassing potentially broken tokenizer template)
    prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    for m in messages:
        role = "user" if isinstance(m, HumanMessage) else "assistant"
        prompt += f"<|im_start|>{role}\n{m.content}<|im_end|>\n"
    
    # Force the model into Agent Mode by starting its response
    prompt += "<|im_start|>assistant\nThought:"
    
    inputs = tokenizer([prompt], return_tensors="pt").to(model.device)
    QWEN_EOS_TOKEN_ID = 151645
    
    print(f"[DEBUG] Processing query: {messages[-1].content}")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=256,
            temperature=0.3,
            repetition_penalty=1.1,
            eos_token_id=QWEN_EOS_TOKEN_ID,
            pad_token_id=QWEN_EOS_TOKEN_ID
        )
        
    full_response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    
    # Prepend the forced "Thought:" back to the response
    full_response = "Thought:" + full_response
    print(f"[DEBUG] Raw Model Output: {full_response}")
    
    # SAFETY: Clean up the response
    clean_response = full_response.split("<|im_end|>")[0].split("<|im_start|>")[0].split("<|endoftext|>")[0].strip()
    
    # --- TOOL PARSING LOGIC ---
    ai_message = AIMessage(content=clean_response)
    
    if "Action:" in clean_response:
        try:
            # Example: "Action: hybrid_search('tax rates')"
            action_part = clean_response.split("Action:")[1].strip()
            tool_name = action_part.split("(")[0].strip()
            tool_input = action_part.split("(")[1].split(")")[0].strip().strip("'").strip('"')
            
            tool_call = {
                "name": tool_name,
                "args": {"query": tool_input},
                "id": "call_" + str(len(messages)),
                "type": "tool_call"
            }
            ai_message.tool_calls = [tool_call]
            print(f"[DEBUG] Parsed Tool Call: {tool_name}({tool_input})")
        except Exception as e:
            print(f"[ERROR] Tool parsing failed: {e}")
            ai_message.content = clean_response.split("Action:")[0].strip()

    return {"messages": [ai_message]}

# --- 4. LangGraph Definition ---
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "The history of messages"]

def should_continue(state):
    last_message = state['messages'][-1]
    # Standard LangGraph check for tool calls
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        return "action"
    return END

workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("action", tool_node)
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue)
workflow.add_edge("action", "agent")

# Compile the graph
agent_executor = workflow.compile()

# --- 5. FastAPI Implementation ---
app = FastAPI(title="Khaleeji AI Agent Backend")

# Add CORS Middleware to allow requests from Vercel and Localhost
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For production, replace with your Vercel URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"], # This covers everything, but ensuring it's recognized
)

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []

@app.get("/health")
async def health_check():
    return {"status": "ok", "model": "loaded"}

@app.post("/chat")
def chat_interaction(request: ChatRequest):
    try:
        # 1. Convert history to LangChain messages
        lc_messages = []
        for h in request.history:
            if h.role == "user":
                lc_messages.append(HumanMessage(content=h.content))
            else:
                lc_messages.append(AIMessage(content=h.content))
        
        # 2. Add current message
        lc_messages.append(HumanMessage(content=request.message))
        
        # 3. Invoke LangGraph Agent
        inputs = {"messages": lc_messages}
        result = agent_executor.invoke(inputs)
        
        # 4. Extract final answer
        final_answer = result["messages"][-1].content
        
        return {
            "response": final_answer,
            "status": "success"
        }
    except Exception as e:
        print(f"[ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "online", "model": BASE_MODEL_NAME}

if __name__ == "__main__":
    print("[INFO] Starting FastAPI server on port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
