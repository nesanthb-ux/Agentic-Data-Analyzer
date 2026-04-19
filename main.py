import asyncio
import os
from dotenv import load_dotenv
from typing import Any

from google.adk.agents.llm_agent import Agent
from google.adk.apps.app import App
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types

load_dotenv()

def create_app():
    # Second agent that trains the model
    model_trainer_agent = Agent(
        name="ModelTrainer",
        model="gemini-3.1-flash-lite-preview",
        instruction="""You are a Machine Learning Data Scientist. 
You are given a recommended ML model to use and the user's data description.
Your task is to write Python code using scikit-learn and pandas that implements and trains the specified model on a sample of the data. 
Explain your code clearly and provide the complete Python script."""
    )

    # First agent that selects the model
    model_selector_agent = Agent(
        name="ModelSelector",
        model="gemini-3.1-flash-lite-preview",
        instruction="""You are an expert ML architect.
Your task is to evaluate the user's data description and problem statement.
First, analyze the problem and state the best machine learning model for this data.
After selecting the model, you MUST use the transfer tool to transfer control to 'ModelTrainer' and pass along the user's request and your model selection.
Do not write code yourself.""",
        sub_agents=[model_trainer_agent]
    )

    # Wrap the root agent in an App
    app = App(
        name="ML_Analyzer",
        root_agent=model_selector_agent
    )
    return app

async def main():
    if not os.environ.get("GEMINI_API_KEY"):
        print("Please set GEMINI_API_KEY environment variable.")
        return

    app = create_app()
    sessions = InMemorySessionService()
    runner = Runner(
        app=app,
        session_service=sessions
    )

    user_id = "user123"
    session_id = "sess123"
    # Many session services create the session automatically or require explicit creation
    # For InMemorySessionService, usually creating session explicitly:
    await sessions.create_session(app_name=app.name, user_id=user_id, session_id=session_id)

    prompt = "I have a dataset of customer demographics, purchase history, and website interaction logs, and I want to predict whether they will churn in the next 30 days."
    new_msg = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    
    print(f"[User] {prompt}\n")
    
    # Run the events
    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=new_msg):
        if event.author != "user" and event.content:
            # We don't want to print empty text parts
            text = "".join(p.text for p in event.content.parts if p.text)
            if text.strip():
                print(f"[{event.author}] {text.strip()}")
        
        # Checking for transfer action
        if event.get_function_responses():
            for resp in event.get_function_responses():
                if resp.name == "transfer_to_agent":
                    print(f"\n--- Transferring to: {event.actions.transfer_to_agent} (via ModelSelector) ---\n")

if __name__ == "__main__":
    asyncio.run(main())
