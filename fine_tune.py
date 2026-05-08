import os

# ── ROCm / AMD GPU environment setup (must happen before torch import) ──────
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "9.4.2"
os.environ["ROCM_PATH"]               = "/opt/rocm"
os.environ["HIP_VISIBLE_DEVICES"]     = "0"
os.environ["CUDA_VISIBLE_DEVICES"]    = "0"   # ROCm maps into the CUDA namespace

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

# ── GPU detection ─────────────────────────────────────────────────────────────
USE_GPU = torch.cuda.is_available()

print("=" * 60)
print(f"[INFO] PyTorch version : {torch.__version__}")
print(f"[INFO] ROCm/CUDA available : {USE_GPU}")
if USE_GPU:
    print(f"[INFO] Active device : {torch.cuda.get_device_name(0)}")
print("=" * 60)

# ── Paths & names ─────────────────────────────────────────────────────────────
# Qwen 2.5 7B - Optimized for Agentic AI
MODEL_NAME   = "Qwen/Qwen2.5-7B-Instruct" 
DATASET_PATH = "/root/gulf_llm_model/khaleeji_bilingual_500k.jsonl"
OUTPUT_DIR   = "/root/gulf_llm_model/khaleeji-qwen2.5-7b-agent"

# ── Quantisation Disabled (MI300X Stability) ──────────────────────────────────
bnb_config = None

# ── Tokeniser ─────────────────────────────────────────────────────────────────
print(f"\n[INFO] Loading tokenizer for {MODEL_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ── Model ─────────────────────────────────────────────────────────────────────
print(f"[INFO] Loading 7B model {MODEL_NAME} in Full BF16 for stability...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=None,
    device_map={"": 0} if USE_GPU else "cpu",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16 if USE_GPU else torch.float32,
    attn_implementation="eager", # Changed from sdpa to eager to fix ROCm 6.2 NaN bug
)
model.config.use_cache = False # Critical for training
model.config.pretraining_tp = 1 


# ── LoRA config ───────────────────────────────────────────────────────────────
lora_config = LoraConfig(
    r=64, # Higher rank for complex agentic reasoning
    lora_alpha=128,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# ── Dataset ───────────────────────────────────────────────────────────────────
# Training on a 100,000 sample subset to fit 4-5 hour window and $14 credit
dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

# Filter out any corrupted or empty samples to prevent NaN
dataset = dataset.filter(lambda x: "messages" in x and len(x["messages"]) > 0)

# ── ChatML Formatter ──────────────────────────────────────────────────────────
def format_chatml(example):
    return {"text": tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )}

print(f"[INFO] Mapping dataset to ChatML format...")
dataset = dataset.map(format_chatml, remove_columns=dataset.column_names)
dataset = dataset.shuffle(seed=42).select(range(min(500000, len(dataset))))
print(f"[INFO] Dataset mapped and shuffled. Size: {len(dataset):,} samples")


# ── Training arguments (AGENTIC PERFORMANCE OPTIMIZED) ──────────────────────
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,   # Reduced for system stability
    gradient_accumulation_steps=16,  # Adjusted to keep effective batch 32
    learning_rate=5e-6,              
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,               
    logging_steps=1,
    num_train_epochs=1,
    max_steps=-1, 
    fp16=False,
    bf16=USE_GPU,
    optim="adamw_torch",             
    max_grad_norm=0.3,               
    save_strategy="steps",
    save_steps=500,                  
    report_to="none",
    gradient_checkpointing=USE_GPU,
    max_length=2048,                 
    packing=False,                   
    dataset_text_field="text",
    dataloader_num_workers=0,        # Serial loading to prevent CPU-based hangs
)

# ── Trainer ───────────────────────────────────────────────────────────────────
print("\n[INFO] Initialising SFTTrainer for Qwen 2.5 7B ...")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    processing_class=tokenizer,
    args=sft_config,
)

# ── Train ─────────────────────────────────────────────────────────────────────
print("\n[INFO] Starting Agentic Fine-tuning (500k samples) ...")
trainer.train()

# ── Save ──────────────────────────────────────────────────────────────────────
print(f"\n[INFO] Saving LoRA weights to {OUTPUT_DIR} ...")
trainer.save_model(OUTPUT_DIR)
print("[INFO] Agentic Fine-tuning completed successfully.")