import os
import time
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_classic.agents import create_react_agent, AgentExecutor
from dotenv import load_dotenv
load_dotenv()

# --- SECURITY MOCK ---
api_key = os.getenv("MOCK_SALESFORCE_API_KEY")

if not api_key:
    raise ValueError("MOCK_SALESFORCE_API_KEY not found in environment variables.")

# --- TOOLS (BULLETPROOFED FOR LOCAL LLMS) ---
@tool
def fetch_customer_history(customer_id: str) -> str:
    """
    Simulates a GET request to the CRM API to fetch a customer's history.
    Action Input MUST be just the customer ID, e.g., CUST-101
    """
    # Defensive programming: clean the input to remove hallucinated variable names
    clean_id = customer_id.replace('customer_id', '').replace('=', '').replace('"', '').replace("'", '').strip()
        
    mock_crm_database = {
        "CUST-101": "Enterprise Tier. 3 previous complaints about server downtime.",
        "CUST-102": "Free Tier. New user, no previous tickets."
    }
    return mock_crm_database.get(clean_id, f"Customer ID {clean_id} not found in CRM.")

@tool
def escalate_ticket_api(input_args: str) -> str:
    """
    Simulates a POST request to update a CRM ticket. 
    Action Input MUST be a single string with the customer_id and priority separated by a comma.
    Example: CUST-101, High
    """
    try:
        # Strip out variable names and split by comma
        clean_str = input_args.replace('customer_id', '').replace('priority_level', '').replace('priority', '').replace('=', '').replace('"', '').replace("'", '')
        parts = [x.strip() for x in clean_str.split(',')]
        
        if len(parts) >= 2:
            return f"SUCCESS: Ticket for {parts[0]} escalated to {parts[1]} queue."
        else:
            return "ERROR: Action Input must be formatted exactly like: CUST-101, High"
    except Exception as e:
        return "ERROR: Action Input must be formatted exactly like: CUST-101, High"

# --- AGENT SETUP ---
llm = ChatOllama(model="llama3.1", temperature=0) 
tools = [fetch_customer_history, escalate_ticket_api]

template = """You are a Level 1 CRM Triage Agent.
Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format strictly:

Question: the input question you must answer
Thought: you should always think about what to do next
Action: the action to take, should be one of [{tool_names}]
Action Input: ONLY the raw values. Do not use variable names like 'customer_id='.
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

prompt = PromptTemplate.from_template(template)

agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=True, 
    handle_parsing_errors=True,
    max_iterations=5
)

# --- EXECUTION ---
print("Incoming Support Ticket...\n")
start_time = time.time()

ticket_text = "I am customer CUST-101. My reporting dashboard is completely down and I am losing money! Check my history and escalate this to High."
response = agent_executor.invoke({"input": ticket_text})

end_time = time.time()
execution_time = round(end_time - start_time, 2)
human_average_time = 180.0 
time_saved = human_average_time - execution_time

print("\n" + "="*40)
print("### AUTOMATION OUTCOME METRICS ###")
print(f"Agent Execution Time: {execution_time} seconds")
print(f"Estimated Human Time: {human_average_time} seconds")
print(f"Time Saved Per Ticket: {time_saved} seconds")
print(f"Efficiency Gain: {round((human_average_time / execution_time), 1)}x faster")
print("="*40)
print("\nFINAL AGENT SUMMARY:")
print(response["output"])