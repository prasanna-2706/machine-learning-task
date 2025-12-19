from transformers import MarianMTModel, MarianTokenizer

# Load pretrained English → Tamil Transformer model
model_name = "Helsinki-NLP/opus-mt-en-ta"
tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

def translate_en_to_ta(text):
    """Translate English text to Tamil using a Transformer model."""
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    translated_tokens = model.generate(**inputs, max_length=128)
    return tokenizer.decode(translated_tokens[0], skip_special_tokens=True)

# --- User Input Loop ---
print("💡 English → Tamil Translator (type 'exit' to quit)")
while True:
    user_text = input("\nEnter English text: ")
    if user_text.lower() == "exit":
        print("Exiting translator... 👋")
        break
    tamil_translation = translate_en_to_ta(user_text)
    print("👉 Tamil Translation:", tamil_translation)
