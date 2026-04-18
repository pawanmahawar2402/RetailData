import os
import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_experimental.agents import create_pandas_dataframe_agent

# Load environment variables
load_dotenv()

def main():
    # 1. Setup API Key
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY not found in .env file.")
        return

    # 2. Load Data
    csv_file = "Retail_Transaction_Dataset.csv"
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} not found.")
        return
    
    try:
        df = pd.read_csv(csv_file)
        print(f"Loaded {csv_file} with {len(df)} rows.")
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # 3. Initialize LLM
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=0
    )

    # 4. Create Agent
    # verbose=True allows us to see the "on the fly" code generation in the console
    agent = create_pandas_dataframe_agent(
        llm,
        df,
        verbose=True,
        allow_dangerous_code=True, # Required for executing generated code
        max_iterations=5
    )

    print("\n🤖 Retail Data Agent Initialized!")
    print("I can generate Python code to analyze your data.")
    print("Type 'exit' or 'quit' to stop.\n")

    # 5. Interactive Loop
    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye!")
                break
            
            if not user_input.strip():
                continue

            print("\n--- Agent Execution ---")
            response = agent.invoke(user_input)
            print("\n--- Final Answer ---")
            print(response['output'])
            print("--------------------\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
