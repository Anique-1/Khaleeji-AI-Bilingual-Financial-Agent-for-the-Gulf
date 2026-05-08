import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/root/gulf_llm_model/khaleeji-qwen2.5-7b-merged"

print(f"Loading bilingual expert model from {MODEL_PATH}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)

test_cases = [
    {
        "name": "English - Zakat",
        "prompt": "What are the rules for Zakat on gold for a Saudi individual according to ZATCA?"
    },
    {
        "name": "Arabic - Zakat",
        "prompt": "ما هي قواعد الزكاة على الذهب للفرد السعودي حسب هيئة الزكاة والضريبة والجمارك؟"
    },
    {
        "name": "English - UAE Tax",
        "prompt": "How does the 9% UAE corporate tax affect small startups in Dubai's mainland?"
    },
    {
        "name": "Arabic - UAE Tax",
        "prompt": "كيف تؤثر ضريبة الشركات بنسبة 9% في الإمارات على الشركات الناشئة الصغيرة في دبي؟"
    },
    {
        "name": "Mixed/Concept - Islamic Finance",
        "prompt": "Explain the concept of Musharakah in Islamic Finance and provide an example of its application in Kuwaiti banks."
    }
]

def generate_response(prompt):
    messages = [
        {"role": "system", "content": "You are Khaleeji AI, a premium financial and legal expert for the Gulf region. You must ALWAYS respond in the same language as the user. If the user asks a question in Arabic, you must respond ONLY in Arabic. If the user asks in English, respond in English."},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        model_inputs.input_ids,
        max_new_tokens=1024,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.split("assistant\n")[-1]

print("\n" + "="*70)
print("   KHALEEJI-FINLLM BILINGUAL PERFORMANCE TEST")
print("="*70 + "\n")

for test in test_cases:
    print(f"🚀 TEST: {test['name']}")
    print(f"📝 PROMPT: {test['prompt']}")
    print("-" * 30)
    response = generate_response(test['prompt'])
    print(response)
    print("=" * 70 + "\n")

print("Bilingual testing complete!")
