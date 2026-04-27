from datasets import Dataset
import random

def get_marketing_examples(max_samples=50):
    subjects = ["Q3 Earnings", "Summer Sale", "Newsletter", "Renewal"]
    bodies = ["Q3 showed 20% growth.", "50% off all items.", "Stay tuned for updates.", "Subscription renews soon."]
    return [f"[MARKETING] Subject: {random.choice(subjects)} \nBody: {random.choice(bodies)}" for _ in range(max_samples)]

def get_chatbot_examples(max_samples=50):
    user_msgs = ["Hello!", "Reset password?", "Joke?", "Goodbye!"]
    bot_msgs = ["Hi! I am an assistant.", "Go to settings.", "Atoms make up everything!", "Have a great day!"]
    return [f"[CHAT] {random.choice(user_msgs)} [SEP] {random.choice(bot_msgs)}" for _ in range(max_samples)]

def get_summary_examples(max_samples=50):
    articles = [
        "The stock market reached an all-time high today as technology shares surged following positive earnings.",
        "Scientists have discovered a new species of deep-sea jellyfish that glows bright purple in the dark.",
        "The local football team won the championship after a last-minute goal in the final seconds of the game."
    ]
    summaries = ["Stocks hit record highs.", "New glowing jellyfish found.", "Local team wins final."]
    return [f"[SUMMARY] {random.choice(articles)} TL;DR: {random.choice(summaries)}" for _ in range(max_samples)]

def prepare_datasets(max_samples=30):
    all_data = (
        [{"text": t, "task": "mkt"} for t in get_marketing_examples(max_samples)] +
        [{"text": t, "task": "chat"} for t in get_chatbot_examples(max_samples)] +
        [{"text": t, "task": "sum"} for t in get_summary_examples(max_samples)]
    )
    random.shuffle(all_data)
    return all_data

def tokenize_function(example, tokenizer):
    return tokenizer(example["text"], padding="max_length", truncation=True, max_length=128)