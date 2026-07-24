import os
from dotenv import load_dotenv
from google import genai

# Load API Key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API Key not found!")

client = genai.Client(api_key=api_key)


class TaskAgent:

    def __init__(self, client):
        self.client = client

    def plan(self, task):
        """Create a plan for completing the task."""

        response = self.client.models.generate_content(
            model="gemini-flash-latest",
            contents=f"""
You are an AI planning agent.

Task:
{task}

Create a numbered execution plan with 4 to 6 steps.
Only return the plan.
"""
        )

        return response.text

    def execute(self, task, plan):
        """Execute the generated plan."""

        response = self.client.models.generate_content(
            model="gemini-flash-latest",
            contents=f"""
You are an AI execution agent.

Task:
{task}

Execution Plan:
{plan}

Execute the plan and produce the final result.
"""
        )

        return response.text


print("=" * 60)
print("TASK PLANNING AGENT")
print("=" * 60)

task = input("\nEnter your task: ")

agent = TaskAgent(client)

print("\nCreating Plan...\n")

plan = agent.plan(task)

print("=" * 60)
print("PLAN")
print("=" * 60)
print(plan)

print("\nExecuting Plan...\n")

result = agent.execute(task, plan)

print("=" * 60)
print("FINAL OUTPUT")
print("=" * 60)
print(result)