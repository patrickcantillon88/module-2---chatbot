# chatbot.py

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Load the model and tokenizer
model_name = "facebook/blenderbot-400M-distill"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Initialize conversation history
conversation_history = []
MAX_HISTORY = 6  # Limit to last 3 exchanges (user + bot)

print("Welcome to your chatbot! Type something to begin or 'exit' to quit.\n")

try:
    while True:
        user_input = input("> ")
        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        if not user_input.strip():
            print("Please enter a message.")
            continue

        # Update and trim conversation history
        conversation_history.append(user_input)
        conversation_history = conversation_history[-MAX_HISTORY:]
        history_string = "\n".join(conversation_history)

        # Tokenize input and generate response
        inputs = tokenizer.encode_plus(history_string, return_tensors="pt")
        outputs = model.generate(**inputs, max_length=60)

        if outputs and len(outputs) > 0:
            response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        else:
            response = "Sorry, I didn't understand that."

        print(response)
        conversation_history.append(response)

except KeyboardInterrupt:
    print("\nSession ended.")
except Exception as e:
    print(f"An error occurred: {e}")
