import os
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env file
load_dotenv()

# Get the API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API Key not found! Please check your .env file.")

# Create Gemini client
client = genai.Client(api_key=api_key)

print("=" * 60)
print("          LLM WORKFLOW USING GOOGLE GEMINI")
print("=" * 60)

while True:
    # Get user input
    question = input("\nEnter your question (type 'exit' to quit): ")

    if question.lower() == "exit":
        print("\nThank you for using the application!")
        break

    try:
        # Send prompt to Gemini
        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=question
        )

        # Display response
        print("\nAI Response:\n")
        print(response.text)

    except Exception as e:
        print(f"\nError: {e}")