from dotenv import load_dotenv
import os
import re
import pandas as pd
from typing import Type
from pydantic import BaseModel, Field

# LangChain imports
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.tools import BaseTool
from langchain_groq import ChatGroq  # ✅ Groq integration

# -------------------------
# 1. Load environment variables
# -------------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY in .env file")

# -------------------------
# 2. Load CSV into pandas DataFrame
# -------------------------
CSV_FILE = "Retail_Transaction_Dataset.csv"

if not os.path.exists(CSV_FILE):
    raise FileNotFoundError(f"❌ Could not find '{CSV_FILE}' in the current directory.")

df = pd.read_csv(CSV_FILE)
print(f"✅ Loaded dataset '{CSV_FILE}' successfully! Shape: {df.shape}")

# -------------------------
# 3. Define DataFrameQuery Tool
# -------------------------
class DataFrameQueryInput(BaseModel):
    query: str = Field(description="Python code to execute on the dataframe 'df'")

class DataFrameQueryTool(BaseTool):
    name: str = "dataframe_query"
    description: str = "Execute Python code on the pandas dataframe 'df' to answer questions"
    args_schema: Type[BaseModel] = DataFrameQueryInput

    def _run(self, query: str) -> str:
        try:
            cleaned_query = self._clean_code_input(query)
            result = eval(cleaned_query, {'df': df, 'pd': pd})
            return str(result)
        except Exception as e:
            return f"Error: {e}"

    def _clean_code_input(self, query: str) -> str:
        """Clean markdown formatting and whitespace"""
        query = re.sub(r'```python\s*', '', query)
        query = re.sub(r'```\s*', '', query)
        lines = [line.strip() for line in query.strip().split('\n') if line.strip()]
        return '\n'.join(lines)

# -------------------------
# 4. Session Memory for Conversation Context
# -------------------------
class SessionMemory:
    def __init__(self, max_history=5):
        self.conversation_history = []
        self.max_history = max_history

    def add_exchange(self, question, answer):
        self.conversation_history.append({"question": question, "answer": answer})
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]

    def get_history_context(self):
        if not self.conversation_history:
            return "No previous conversation."
        context = "Previous conversation:\n"
        for i, exchange in enumerate(self.conversation_history, 1):
            context += f"Q{i}: {exchange['question']}\nA{i}: {exchange['answer']}\n\n"
        return context

session_memory = SessionMemory(max_history=5)

# -------------------------
# 5. Initialize Groq Llama3 Model
# -------------------------
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model="llama3-8b-versatile",
    temperature=0.3,
)

# -------------------------
# 6. Main Agent Function
# -------------------------
def ask_agent_with_memory(question: str):
    history_context = session_memory.get_history_context()
    custom_tool = DataFrameQueryTool()

    prompt = PromptTemplate.from_template("""
    You have access to a pandas dataframe 'df' with fields from a retail transaction dataset.

    Remember the previous context: {history_context}

    Use the following tools: {tools}

    Follow this reasoning format:
    Question: the user question
    Thought: reason about what to do
    Action: one of [{tool_names}]
    Action input: the Python code to run (no markdown or extra text)
    Observation: the output of the code
    Thought: I now know the final answer
    Final Answer: concise answer to the user

    Begin!
    Question: {input}
    Thought: {agent_scratchpad}
    """)

    agent = create_react_agent(llm, [custom_tool], prompt)
    executor = AgentExecutor(agent=agent, tools=[custom_tool], verbose=True, handle_parsing_errors=True)

    result = executor.invoke({'input': question, 'history_context': history_context})
    answer = result['output']

    session_memory.add_exchange(question, answer)
    return answer

# -------------------------
# 7. Example Run
# -------------------------
if __name__ == "__main__":
    print("\n🤖 Groq + Llama3 DataFrame Agent initialized.")
    print("Ask questions about your dataset!")

    user_question = "Which product category has the highest total sales?"
    answer = ask_agent_with_memory(user_question)
    print(f"\n🧠 Agent Answer:\n{answer}")
