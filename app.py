from flask import Flask, render_template, request, jsonify
import json
import os
from dotenv import load_dotenv
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

print("Gemini API Loaded:", bool(os.getenv("GEMINI_API_KEY")))

app = Flask(__name__)

# Load admission data
with open("data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

questions = list(data.keys())
answers = list(data.values())

# TF-IDF setup
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

# Gemini model (stable)
model = genai.GenerativeModel("gemini-1.5-flash")

COLLEGE_CONTEXT = """
You are an AI College Admission Assistant.
Answer politely and clearly.
If asked to suggest colleges, list well-known ones.
If unsure, give a general helpful response.
"""

# ---------------- GEMINI RESPONSE ----------------
def get_gemini_response(user_input):
    try:
        prompt = COLLEGE_CONTEXT + "\nUser Question: " + user_input
        response = model.generate_content(prompt)

        # Safe extraction
        if hasattr(response, "text") and response.text:
            return response.text.strip()

        if hasattr(response, "candidates") and response.candidates:
            return response.candidates[0].content.parts[0].text.strip()

        raise Exception("Empty Gemini response")

    except Exception as e:
        print("Gemini Error:", e)

        return "Sorry  I’m having trouble answering that right now."

# ---------------- MAIN LOGIC ----------------
def get_response(user_input):
    text = user_input.lower().strip()

    # Greetings
    if any(x in text for x in ["hi", "hello", "hey"]):
        return "Hi!  I’m your admission assistant. How can I help you?"

    # Small talk
    if any(x in text for x in ["how are you", "how r u", "how are u"]):
        return "I’m doing great  Thanks for asking! How can I help you with admissions?"

    #  Identity
    if any(x in text for x in ["who are you", "what are you", "your name"]):
        return (
            "I am an AI-powered College Admission Chatbot. "
            "I help students with admission process, eligibility, "
            "courses, fees, scholarships, and placements."
        )

    # FORCE GEMINI for suggestions / lists
    if any(x in text for x in [
        "suggest", "recommend", "college", "engineering",
        "best college", "top college", "good college"
    ]):
        return get_gemini_response(user_input)

    # TF-IDF for factual admission FAQs
    user_vector = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vector, question_vectors)
    best_match = similarity.argmax()
    score = similarity[0][best_match]

    if score >= 0.4:
        return answers[best_match]

    #Final fallback
    return get_gemini_response(user_input)

# ---------------- ROUTES ----------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    try:
        user_message = request.json.get("message", "")
        reply = get_response(user_message)
        return jsonify({"reply": reply})
    except Exception as e:
        print("Chat Error:", e)
        return jsonify({"reply": "Something went wrong. Please try again."})

if __name__ == "__main__":
    app.run(debug=True)
