import json
import subprocess

prompts = [
    "How do I calculate Zakat on my stocks in Saudi Arabia?",
    "What are the requirements for a foreign tech company to open a branch in Riyadh under Vision 2030?",
    "Explain the 9% UAE Corporate Tax for a company with 500,000 AED annual profit."
]

print("Starting Multi-Prompt Test on GPU...")
results = []
for p in prompts:
    print(f"[*] Testing prompt: {p}")
    # Use the Ollama API directly via curl for more reliable script output
    cmd = [
        "curl", "-s", "-X", "POST", "http://localhost:11434/api/generate",
        "-d", json.dumps({
            "model": "muhammadanique81/Khaleeji-FinLLM-7B-Instruct",
            "prompt": p,
            "stream": False
        })
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    try:
        response_json = json.loads(res.stdout)
        results.append({
            "prompt": p,
            "response": response_json.get("response", "ERROR: No response field")
        })
    except Exception as e:
        results.append({
            "prompt": p,
            "response": f"ERROR parsing JSON: {str(e)}\nRaw: {res.stdout}"
        })

output_file = "/root/gulf_llm_model/multi_prompt_results.json"
with open(output_file, "w") as f:
    json.dump(results, f, indent=4)
print(f"Test complete. Results saved to {output_file}")
