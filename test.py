"""
test.py
───────
Simple diagnostic script to test Google Gemini API functionality.
Asks: "What is the capital of India?"
Usage:
    .conda\python.exe test.py
"""
import os
import sys
from dotenv import load_dotenv

# Load .env
load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY", "").strip()
model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

print("=" * 65)
print("  GEMINI API TEST")
print("=" * 65)

if not api_key:
    print("\n❌ ERROR: GEMINI_API_KEY is not set in your .env file!")
    sys.exit(1)

masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else "***"
print(f"• Model   : {model_name}")
print(f"• API Key : {masked_key}")
print("=" * 65)

from google import genai

client = genai.Client(api_key=api_key)

question = "What is the capital of India?"
print(f"\nQuestion: \"{question}\"")
print("Sending request to Gemini...\n")

try:
    response = client.models.generate_content(
        model=model_name,
        contents=question,
    )
    answer = response.text.strip()
    print("=" * 65)
    print(f"Answer: {answer}")
    print("=" * 65)
    print("\n✅ OK - Gemini API is working properly!")

except Exception as exc:
    print("=" * 65)
    print(f"❌ ERROR: {type(exc).__name__}: {exc}")
    print("=" * 65)
    sys.exit(1)
