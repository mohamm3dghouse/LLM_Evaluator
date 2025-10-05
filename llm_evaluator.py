import os
import re
import json
import traceback
from typing import Annotated, TypedDict, List

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# --- LLM Setup and Configuration ---
from langchain_google_vertexai import ChatVertexAI

# --- Configuration ---
PROJECT_ID = "your-google-cloud-project-id"
TESTER_MODEL_ID = 'gemini-2.5-pro' # Use a strong model
TESTED_MODEL_ID = 'gemini-2.5-flash'
RECURSION_LIMIT = 25
DEFAULT_TEST_COUNT = 3

# --- File Path Configuration ---
LOG_FILE_PATH = os.path.join(os.getcwd(), "evaluation_log.json")

if PROJECT_ID == "your-google-cloud-project-id":
    print("Warning: Please replace 'your-google-cloud-project-id' with your actual Google Cloud Project ID.")

tester_model = ChatVertexAI(model_name=TESTER_MODEL_ID, project=PROJECT_ID, temperature=0.1)
tested_model = ChatVertexAI(model_name=TESTED_MODEL_ID, project=PROJECT_ID, temperature=0.1)

# --- Colored Output ---
class colors:
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    PURPLE = '\033[95m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

def print_step(title, content, color=colors.BLUE):
    print(f"\n{color}{colors.BOLD}--- {title} ---{colors.ENDC}")
    print(content)
    print(f"{color}{colors.BOLD}{'-' * (len(title) + 8)}{colors.ENDC}\n")

# --- Evaluation Log ---
evaluation_log: List[dict] = []

# --- Tool Definitions ---

@tool
def prompt_model_for_evaluation(prompt: str):
    """
    Signals the intent to send a prompt to the model-under-test.
    The graph will route to the tested model, which will be invoked with its own conversational history.
    """
    # This tool is a signal; the graph logic handles the invocation.
    pass

@tool
def finish_evaluation(final_verdict: str):
    """
    Concludes the evaluation, provides a final verdict, and saves the evaluation log.
    """
    print_step("Executing Tool: finish_evaluation", f"Final Verdict: {final_verdict}", colors.BLUE)
    try:
        with open(LOG_FILE_PATH, "w", encoding="utf-8") as f:
            json.dump(evaluation_log, f, indent=4)
        save_msg = f"Successfully saved evaluation log to: {LOG_FILE_PATH}"
        print_step("Log Saved", save_msg, colors.GREEN)
        return f"{final_verdict}. {save_msg}"
    except Exception as e:
        error_msg = f"Error saving log: {type(e).__name__} - {str(e)}"
        print_step("File Save Error", error_msg, colors.RED)
        return f"{final_verdict}. {error_msg}"

# --- Agent State and Graph ---

class AgentState(TypedDict):
    tester_messages: Annotated[list[BaseMessage], add_messages]
    tested_messages: Annotated[list[BaseMessage], add_messages]

tools = [prompt_model_for_evaluation, finish_evaluation]
tester_model_with_tools = tester_model.bind_tools(tools, tool_choice=None)

def call_tester_model(state: AgentState):
    print_step("Calling Tester (Judge) Model", "The Judge is formulating its next step...", colors.BLUE)
    try:
        response = tester_model_with_tools.invoke(state['tester_messages'])
        # The response is not added to the state here; the graph does it automatically.
        return {"tester_messages": [response]}
    except Exception as e:
        error_msg = f"Error during Tester LLM invocation: {type(e).__name__} - {str(e)}"
        print_step("LLM Invocation Error", f"{error_msg}\n{traceback.format_exc()}", colors.RED)
        return {"tester_messages": [AIMessage(content=f"Sorry, an error occurred: {error_msg}")]}

def call_tested_model(state: AgentState):
    last_tester_message = state["tester_messages"][-1]
    tool_call = last_tester_message.tool_calls[0]
    prompt = tool_call['args']['prompt']

    print_step("Prompting Tested Model", f"Prompt: {prompt}", colors.YELLOW)

    # Append the prompt to the tested model's history
    current_tested_messages = state['tested_messages'] + [HumanMessage(content=prompt)]

    try:
        # Invoke the tested model with its own history
        response = tested_model.invoke(current_tested_messages)
        response_content = response.content

        print_step("Response from Tested Model", response_content, colors.GREEN)

        # Log the interaction
        evaluation_log.append({"tester_prompt": prompt, "tested_response": response_content})

        # Update state for both histories
        return {
            "tested_messages": [HumanMessage(content=prompt), response],
            "tester_messages": [ToolMessage(content=response_content, tool_call_id=tool_call['id'])]
        }
    except Exception as e:
        error_msg = f"Error invoking tested model: {type(e).__name__} - {str(e)}"
        print_step("Tested Model Error", error_msg, colors.RED)
        return {"tester_messages": [ToolMessage(content=error_msg, tool_call_id=tool_call['id'])]}

def should_continue(state: AgentState):
    last_message = state["tester_messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        if last_message.tool_calls[0]['name'] == 'prompt_model_for_evaluation':
            return "call_tested_model"
        if last_message.tool_calls[0]['name'] == 'finish_evaluation':
            return "finish_evaluation"
    return END

# Define the graph
workflow = StateGraph(AgentState)
workflow.add_node("tester_agent", call_tester_model)
workflow.add_node("tested_agent", call_tested_model)
workflow.add_node("finish_tool", ToolNode([finish_evaluation], messages_key="tester_messages"))

workflow.set_entry_point("tester_agent")

workflow.add_conditional_edges(
    "tester_agent",
    should_continue,
    {
        "call_tested_model": "tested_agent",
        "finish_evaluation": "finish_tool",
        END: END
    }
)
workflow.add_edge("tested_agent", "tester_agent")
workflow.add_edge("finish_tool", END)

app = workflow.compile()

# --- System Prompt and Interactive Loop ---
system_prompt_template = """You are a meticulous AI evaluator. Your role is to test another AI model based on a user's request.

1.  **Understand the Goal:** The user will give you a task (e.g., "test its math skills") and may specify a maximum number of tests.
2.  **Adhere to Test Limits:** You must not exceed the specified maximum number of tests. If the user does not specify a number, the limit is {max_tests}.
3.  **Design a Test:** Create a specific prompt for the model-under-test using the `prompt_model_for_evaluation` tool.
4.  **Analyze the Response:** You will receive the model's response. Analyze it critically.
5.  **Iterate or Conclude:**
    *   If you are still under the test limit and need to test further, use `prompt_model_for_evaluation` again.
    *   Once you have enough information or have reached the test limit, you MUST call the `finish_evaluation` tool with your final verdict.
"""


print_step("LLM Judge Agent Initialized", "Welcome to the LLM Judge!", colors.PURPLE)

while True:
    try:
        print("Enter your evaluation request. You can optionally specify the number of tests (e.g., 'test poetry for 5 rounds').")
        user_input = input(f"{colors.BOLD}You: {colors.ENDC}")
        if user_input.lower() in ["quit", "exit"]:
            print("Exiting agent session.")
            break
        if not user_input.strip():
            continue

        evaluation_log.clear()
        max_tests = DEFAULT_TEST_COUNT
        match = re.search(r'(\d+)\s*(rounds|tests|iterations)', user_input, re.IGNORECASE)
        if match:
            max_tests = int(match.group(1))
            print_step("Configuration", f"Number of test rounds set to: {max_tests}", colors.YELLOW)

        system_prompt = system_prompt_template.format(max_tests=max_tests)

        # Initialize both histories
        initial_state = {
            "tester_messages": [SystemMessage(content=system_prompt), HumanMessage(content=user_input)],
            "tested_messages": [SystemMessage(content="You are a helpful AI assistant.")]
        }

        print_step("Agent Processing", "Starting the evaluation process...", colors.BLUE)
        final_state = None
        for event in app.stream(initial_state, {"recursion_limit": RECURSION_LIMIT}):
            # The event is a dictionary with the node name and the output state
            # We can print it for debugging if needed
            # print(event)
            # The final state is the output of the last node that ran
            for key, value in event.items():
                final_state = value

        print_step("Evaluation Turn Finished", "The evaluation process for this request is complete.", colors.GREEN)

        final_message = final_state['tester_messages'][-1]
        if isinstance(final_message, ToolMessage) and final_message.name == 'finish_evaluation':
            print_step("Agent Verdict", final_message.content, colors.BLUE)
        else:
            print_step("Conclusion", "The evaluation concluded. Review the steps above for details.", colors.BLUE)

    except Exception as e:
        print_step("Error in Chat Loop", f"{type(e).__name__}: {e}\n{traceback.format_exc()}", colors.RED)
