from flask import Flask, render_template, request, session
from transformers import MarianMTModel, MarianTokenizer

app = Flask(__name__)
app.secret_key = "translator_secret_key"

# 20+ Supported Language Models
MODELS = {
    "en-fr": "Helsinki-NLP/opus-mt-en-fr",
    "en-hi": "Helsinki-NLP/opus-mt-en-hi",
    "en-de": "Helsinki-NLP/opus-mt-en-de",
    "en-es": "Helsinki-NLP/opus-mt-en-es",
    "en-it": "Helsinki-NLP/opus-mt-en-it",
    "en-ru": "Helsinki-NLP/opus-mt-en-ru",
    "en-zh": "Helsinki-NLP/opus-mt-en-zh",
    "en-ja": "Helsinki-NLP/opus-mt-en-jap",
    "en-ko": "Helsinki-NLP/opus-mt-en-ko",
    "en-ar": "Helsinki-NLP/opus-mt-en-ar",
    "en-pt": "Helsinki-NLP/opus-mt-en-pt",
    "en-nl": "Helsinki-NLP/opus-mt-en-nl",
    "en-sv": "Helsinki-NLP/opus-mt-en-sv",
    "en-pl": "Helsinki-NLP/opus-mt-en-pl",
    "en-tr": "Helsinki-NLP/opus-mt-en-tr",
    "en-id": "Helsinki-NLP/opus-mt-en-id",
    "en-vi": "Helsinki-NLP/opus-mt-en-vi",
    "en-th": "Helsinki-NLP/opus-mt-en-th",
    "en-el": "Helsinki-NLP/opus-mt-en-el",
    "en-ro": "Helsinki-NLP/opus-mt-en-ro",
}

loaded_models = {}

def load_model(pair):
    if pair not in loaded_models:
        tokenizer = MarianTokenizer.from_pretrained(MODELS[pair])
        model = MarianMTModel.from_pretrained(MODELS[pair])
        loaded_models[pair] = (tokenizer, model)
    return loaded_models[pair]

@app.route("/", methods=["GET", "POST"])
def index():
    if "history" not in session:
        session["history"] = []

    translated_text = ""
    original_text = ""
    selected_lang = "en-fr"

    if request.method == "POST":
        if "clear" in request.form:
            session["history"] = []
            return render_template("index.html", history=[])

        original_text = request.form.get("text")
        selected_lang = request.form.get("language")

        if original_text.strip():
            tokenizer, model = load_model(selected_lang)
            tokens = tokenizer(original_text, return_tensors="pt", padding=True)
            translated = model.generate(**tokens)
            translated_text = tokenizer.decode(translated[0], skip_special_tokens=True)

            session["history"].append({
                "lang": selected_lang,
                "input": original_text,
                "output": translated_text
            })
            session.modified = True

    return render_template(
        "index.html",
        translated_text=translated_text,
        original_text=original_text,
        selected_lang=selected_lang,
        history=session.get("history", [])
    )

if __name__ == "__main__":
    app.run(debug=True)