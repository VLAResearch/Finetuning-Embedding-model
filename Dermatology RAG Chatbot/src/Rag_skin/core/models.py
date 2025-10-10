from google import genai
from google.genai.errors import APIError

def generate_gemini_response(client: genai.Client, prompt: str) -> str:
    print("\n--- CALLING Gemini LLM ---")
    try:
        response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
        return response.text
    except APIError as e:
        return f"Lỗi API Gemini: {e}"
    except Exception as e:
        return f"Lỗi không xác định khi gọi Gemini: {e}"
