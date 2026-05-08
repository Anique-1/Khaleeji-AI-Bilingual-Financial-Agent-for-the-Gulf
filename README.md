# 🐪 Khaleeji AI: Bilingual Financial Agent for the Gulf Region

![Khaleeji AI Banner](./Khaleeji%20AI%20Cover%20Image.png)

**Khaleeji AI** is a state-of-the-art, bilingual (Arabic/English) AI ecosystem designed to revolutionize financial and legal advisory in the Middle East. Built for the **AMD & LabLab AI Hackathon**, it combines a custom fine-tuned 7B parameter LLM with an autonomous agentic layer to provide high-precision insights into GCC-specific regulations.

---

## 🚀 Live Ecosystem
- 🌐 **Web Interface:** [khaleeji-ai.vercel.app](https://khaleeji-ai.vercel.app/)
- 💻 **Frontend Code:** [GitHub Repository](https://github.com/Anique-1/Khaleeji-AI)
- 🤖 **Ollama Hub:** [muhammadanique81/Khaleeji-FinLLM-7B-Instruct](https://ollama.com/muhammadanique81/Khaleeji-FinLLM-7B-Instruct)
- 📦 **Model Weights (Hugging Face):** [anique-1/khaleeji-qwen2.5-7b-finllm](https://huggingface.co/anique-1/khaleeji-qwen2.5-7b-finllm)
- ⚙️ **Inference Server:** [Hugging Face Space](https://huggingface.co/spaces/anique-1/khaleeji-FinLLM-ai-agent)
- 💻 **Frontend Code:** [GitHub Repository](https://github.com/Anique-1/Khaleeji-AI)

---

## ✨ Key Features
- **🌍 Bilingual Intelligence:** Native-level fluency in English and formal Financial Arabic, shifting seamlessly based on user intent.
- **📈 Specialized Domain Knowledge:** Deep expertise in **UAE Corporate Tax**, **Saudi Vision 2030 FDI laws**, **DIFC/ADGM regulations**, and **Islamic Finance (Zakat)**.
- **🤖 Autonomous Agentic Layer:** Powered by **LangGraph**, the system performs real-time web search (via Tavily) to verify the latest regional market news before responding.
- **⚡ High-Performance Inference:** Optimized with **4-bit quantization** and **bfloat16** for lightning-fast token streaming.

---

## 🛠️ Technical Architecture

```mermaid
graph TD
    User([User Query]) --> Frontend[Next.js Web Interface]
    Frontend --> Agent[LangGraph Agentic Layer]
    Agent --> Search[Tavily Real-time Search]
    Agent --> LLM[Khaleeji-FinLLM 7B - Qwen2.5]
    LLM --> AMD[AMD MI210 GPU / ROCm Ecosystem]
    Search --> Agent
    Agent --> Result[Bilingual Financial Advice]
    Result --> User
```

### **Hardware & Training:**
- **Inference:** Hosted on **AMD Developer Cloud (mx3001z)**.
- **Training:** 16-hour continuous fine-tuning run on **AMD MI210 GPUs** via **ROCm**.
- **Quantization:** 8-bit GGUF (Ollama) and 4-bit BitsAndBytes (Backend).

---

## 💻 Quick Start (Ollama)

Run the model locally in seconds:

```bash
ollama run muhammadanique81/Khaleeji-FinLLM-7B-Instruct
```

---

## 📁 Project Structure

```text
├── khaleeji-ai/            # Frontend (Next.js & Tailwind)
├── agent_backend.py        # LangGraph Agentic Logic
├── khaleeji_agent_backend.py # FastAPI Inference Server
├── fine_tune.py            # LoRA Training Script (AMD Optimized)
├── merge_lora.py           # Weight Merging Script
└── Modelfile               # Ollama Configuration
```

---

## 🤝 Acknowledgments
Built with ❤️ by **Muhammad Anique** using the **AMD Developer Cloud** and **LabLab AI** infrastructure. Special thanks to the AMD ROCm team for the seamless hardware integration.

---

### 📄 License
This project is open-sourced under the MIT License. Model weights are available on Hugging Face for community research.
