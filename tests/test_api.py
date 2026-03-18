"""Test DeerAPI connectivity."""
import os
import sys
from pathlib import Path

import openai

# Load .env
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

API_KEY = os.environ.get("DEERAPI_API_KEY", "")
BASE_URL = "https://api.deerapi.com/v1"
MODEL = "gemini-3.1-pro-preview"


def test_api():
    if not API_KEY or API_KEY == "your-api-key-here":
        print("ERROR: Please set DEERAPI_API_KEY in .env file")
        print(f"  File: {env_path}")
        sys.exit(1)

    print(f"Base URL: {BASE_URL}")
    print(f"Model: {MODEL}")
    print(f"API Key: {API_KEY[:8]}...{API_KEY[-4:]}")
    print()

    client = openai.OpenAI(api_key=API_KEY, base_url=BASE_URL)

    print("Sending test request...")
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": "Say 'API connection successful' in one sentence."}
            ],
            max_tokens=50,
            temperature=0.1,
        )
        content = response.choices[0].message.content
        model = response.model
        usage = response.usage
        print(f"Model: {model}")
        print(f"Response: {content}")
        if usage:
            print(f"Tokens: prompt={usage.prompt_tokens}, "
                  f"completion={usage.completion_tokens}")
        print("\nAPI connection successful!")
    except openai.AuthenticationError as e:
        print(f"Authentication error: {e}")
        sys.exit(1)
    except openai.APIConnectionError as e:
        print(f"Connection error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    test_api()
