import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/root/gulf_llm_model/khaleeji-qwen2.5-7b-merged"

print(f"Loading merged model from {MODEL_PATH}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

prompts = [
    "Explain the Zakat calculation requirements for a Saudi company registered under ZATCA rules.",
    "What are the current VAT regulations in the UAE and how do they impact retail businesses?",
    "Analyze the potential investment opportunities in Qatar's North Field Expansion project for international investors.",
    "Compare the corporate tax systems of Saudi Arabia and the UAE for a multinational financial services firm."
]

def generate_response(prompt):
    messages = [
        {"role": "system", "content": "You are Khaleeji AI, a premium financial expert for the Gulf region. Provide detailed, accurate, and professional financial advice and analysis."},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        model_inputs.input_ids,
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.split("assistant\n")[-1]

print("\n--- STARTING INFERENCE TEST ---\n")

for i, prompt in enumerate(prompts):
    print(f"TEST {i+1}: {prompt}")
    print("-" * 50)
    response = generate_response(prompt)
    print(response)
    print("-" * 50 + "\n")

print("Inference test complete!")
