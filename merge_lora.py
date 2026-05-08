import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
LORA_WEIGHTS_DIR = "./khaleeji-qwen2.5-7b-agent"
MERGED_OUTPUT_DIR = "./khaleeji-qwen2.5-7b-merged"

print(f"Loading base model: {BASE_MODEL_NAME}...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

print(f"Loading tokenizer: {BASE_MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)

print(f"Merging LoRA weights from {LORA_WEIGHTS_DIR} into base model...")
model = PeftModel.from_pretrained(base_model, LORA_WEIGHTS_DIR)
merged_model = model.merge_and_unload()

print(f"Saving merged model to {MERGED_OUTPUT_DIR}...")
merged_model.save_pretrained(MERGED_OUTPUT_DIR)
tokenizer.save_pretrained(MERGED_OUTPUT_DIR)

print("Merging complete!")

# --- Hugging Face Deployment ---
PUSH_TO_HUB = False # Set to True to push to Hugging Face
REPO_ID = "username/khaleeji-qwen2.5-7b-agent" # Replace with your HF repo ID

if PUSH_TO_HUB:
    print(f"Pushing merged model to Hugging Face Hub: {REPO_ID}...")
    merged_model.push_to_hub(REPO_ID)
    tokenizer.push_to_hub(REPO_ID)
    print("Pushing complete!")
else:
    print("\n[TIP] To deploy to Hugging Face:")
    print(f"1. Set PUSH_TO_HUB = True in {os.path.basename(__file__)}")
    print("2. Run 'huggingface-cli login' on the remote server")
    print(f"3. Run 'python3 {os.path.basename(__file__)}'")
