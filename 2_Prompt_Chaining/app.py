import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API Key not found!")

# Create Gemini client
client = genai.Client(api_key=api_key)


def generate_summary(topic):
    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=f"Generate a concise summary (150-200 words) about {topic}."
    )
    return response.text


def extract_key_points(summary):
    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=f"""
Based on the summary below, extract the five most important key points.

Summary:
{summary}
"""
    )
    return response.text


def generate_questions(summary, key_points):
    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=f"""
Using the summary and key points below, generate three thoughtful questions.

Summary:
{summary}

Key Points:
{key_points}
"""
    )
    return response.text


print("=" * 60)
print("PROMPT CHAINING USING GOOGLE GEMINI")
print("=" * 60)

topic = input("\nEnter a topic: ")

print("\nGenerating Summary...")
summary = generate_summary(topic)

print("Extracting Key Points...")
key_points = extract_key_points(summary)

print("Generating Questions...")
questions = generate_questions(summary, key_points)

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(summary)

print("\n" + "=" * 60)
print("KEY POINTS")
print("=" * 60)
print(key_points)

print("\n" + "=" * 60)
print("QUESTIONS")
print("=" * 60)
print(questions)