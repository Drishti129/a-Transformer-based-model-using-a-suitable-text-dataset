import gradio as gr
from transformers import pipeline

# Load the fine-tuned pipeline
pipe = pipeline("text-generation", model="./gen_ai_model/checkpoint-335")

def chat_fn(message):
    prompt = f"Chat Context: {message} \nBot Response:"
    out = pipe(prompt, max_new_tokens=50)[0]['generated_text']
    return out.split("Bot Response:")[1].strip()

def summarize_fn(text):
    prompt = f"Article: {text} \nSummary:"
    out = pipe(prompt, max_new_tokens=60)[0]['generated_text']
    return out.split("Summary:")[1].strip()

# Build the UI [cite: 11, 26]
with gr.Blocks() as demo:
    gr.Markdown("# Multi-Task GenAI Tutorial")
    with gr.Tab("Conversational Chat"):
        chat_input = gr.Textbox(label="User Message")
        chat_output = gr.Textbox(label="Bot Response")
        chat_btn = gr.Button("Send")
        chat_btn.click(chat_fn, inputs=chat_input, outputs=chat_output)
        
    with gr.Tab("Text Summarization"):
        sum_input = gr.Textbox(label="Full Article", lines=5)
        sum_output = gr.Textbox(label="Summary")
        sum_btn = gr.Button("Summarize")
        sum_btn.click(summarize_fn, inputs=sum_input, outputs=sum_output)

demo.launch() #