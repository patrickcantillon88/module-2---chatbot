# app.py

from flask import Flask, request, send_from_directory
from flask_cors import CORS
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Initialize Flask app
app = Flask(__name__, static_folder='static')
CORS(app)

# Load model and tokenizer
model_name = "facebook/blenderbot-400M-distill"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# Initialize conversation history
conversation_history = []
MAX_HISTORY = 6  # Limit to last 3 exchanges (user + bot)

@app.route('/')
def home():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/chatbot', methods=['POST'])
def chatbot():
    try:
        data = request.get_json()
        input_text = data.get('prompt', '').strip()

        if not input_text:
            return "Please enter a message.", 400

        # Use simple tokenization without special tokens
        inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=50, truncation=True)
        
        # Generate with simpler, more reliable parameters
        with tokenizer.as_target_tokenizer():
            outputs = model.generate(
                inputs,
                max_new_tokens=30,
                do_sample=True,
                temperature=0.9,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Extract only the new tokens (response)
        try:
            input_length = inputs.shape[1]
            if len(outputs[0]) > input_length:
                response_tokens = outputs[0][input_length:]
                response = tokenizer.decode(response_tokens, skip_special_tokens=True).strip()
            else:
                response = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            
            # Fallback responses if empty or same as input
            if not response or response == input_text or len(response) < 2:
                import random
                fallbacks = [
                    "That's interesting! What else is on your mind?",
                    "Tell me more about that.",
                    "I'd love to hear more details.",
                    "What would you like to talk about?",
                    "How can I help you today?"
                ]
                response = random.choice(fallbacks)
                
        except (IndexError, AttributeError) as decode_error:
            print(f"Decode error: {decode_error}")
            response = "Sorry, I'm having trouble processing that. Could you try again?"

        return response

    except Exception as e:
        print(f"Full error: {str(e)}")
        return "Hello! How can I help you?", 200

if __name__ == '__main__':
    app.run(debug=True, port=4000)
