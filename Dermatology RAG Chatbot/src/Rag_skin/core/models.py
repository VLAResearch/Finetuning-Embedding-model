import google.generativeai as genai
import os

def generate_gemini_response(prompt: str) -> str:
    print("\n--- CALLING Gemini LLM ---")
    try:
        GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', "REPLACED_GEMINI_KEY")
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel(model_name="models/gemini-2.5-flash")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Lỗi khi gọi Gemini: {e}"
