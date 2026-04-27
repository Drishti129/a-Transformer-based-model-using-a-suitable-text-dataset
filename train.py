import inspect
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import load_dataset, concatenate_datasets

# 1. Load Model and Tokenizer 
model_name = "distilgpt2" 
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained(model_name)

# 2. Data Formatting Functions [cite: 8, 9, 19]
def format_data(examples):
    # Wikipedia Fine-tuning [cite: 4]
    # Keep one output per input row so batched map does not break.
    texts = examples['text']
    return tokenizer(texts, truncation=True, padding="max_length", max_length=128)

def format_chat(examples):
    # Chat/Text Task using ag_news [cite: 8]
    # Format: label followed by text for multi-task learning
    formatted = [f"Text: {txt} <|endoftext|>" 
                 for txt in examples['text']]
    return tokenizer(formatted, truncation=True, padding="max_length", max_length=128)

def format_sum(examples):
    # Summarization Task: Article -> Summary [cite: 9]
    formatted = [f"Article: {a} \nSummary: {s} <|endoftext|>" 
                 for a, s in zip(examples['document'], examples['summary'])]
    return tokenizer(formatted, truncation=True, padding="max_length", max_length=128)

# 3. Load and Process Subsets (Demo Mode) [cite: 17, 24]
wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="train[:500]")
wiki = wiki.filter(lambda example: len(example["text"]) > 10).map(format_data, batched=True, remove_columns=['text'])
chat = load_dataset("ag_news", split="train[:500]").map(format_chat, batched=True, remove_columns=['text', 'label'])
summ = load_dataset("xsum", split="train[:500]").map(format_sum, batched=True, remove_columns=['document', 'summary'])

# Combine for Multi-Task Fine-tuning [cite: 9]
combined_dataset = concatenate_datasets([wiki, chat, summ])

# 4. Training [cite: 19, 20]
strategy_kwargs = {}
if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters:
    strategy_kwargs["eval_strategy"] = "no"
else:
    strategy_kwargs["evaluation_strategy"] = "no"

training_args = TrainingArguments(
    output_dir="./gen_ai_model",
    per_device_train_batch_size=4,
    num_train_epochs=1, # Adjusted for time efficiency 
    save_steps=500,
    logging_steps=100,
    **strategy_kwargs,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=combined_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

trainer.train()
model.save_pretrained("./gen_ai_model") # [cite: 20]
tokenizer.save_pretrained("./gen_ai_model")