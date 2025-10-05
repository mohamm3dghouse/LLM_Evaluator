# LangGraph LLM Judge Agent

This project implements a sophisticated AI agent using LangGraph that acts as an "LLM Judge." It uses a more capable LLM (the "Tester" or "Judge") to evaluate the performance of another LLM (the "Tested") based on user-defined tasks. The script now supports full conversational context for both models, allowing for more nuanced and realistic evaluations.

## Features

- **Conversational Evaluation:** The tested model maintains its own conversational history, allowing the Judge to evaluate its performance even in a multi-turn dialogue.
- **LLM-as-a-Judge:** Automates the evaluation of a language model's capabilities.
- **Configurable Test Rounds:** Specify the number of evaluation rounds per task, with a default setting for quick tests.
- **JSON Logging:** Automatically saves a log of the entire evaluation to a file named `evaluation_log.json` in the current working directory.
- **Color-Coded Output:** Terminal output is styled with colors to clearly distinguish between the Judge's actions, the tested model's responses, and system messages.
- **LLM Agnostic:** Easily configure different models for both the Judge and the model being tested.
- **Extensible:** Built on LangGraph, allowing for the addition of more complex evaluation tools and logic.

## Prerequisites

- Python 3.10+
- A Large Language Model (LLM) that supports tool calling for the "Judge" role.
- An LLM to be evaluated.
- For the default configuration (Google Gemini):
    - Access to Google Cloud Platform and a configured project.
    - `gcloud` CLI authenticated with your GCP account.

## Installation

1.  **Download the `llm_evaluator.py` script.**

2.  **Install the required Python libraries:**

    ```bash
    pip install -r requirements.txt
    ```
    Depending on your chosen LLMs, you might need to install additional libraries (e.g., `langchain-openai`).

## Configuration

The script is designed for easy configuration of the language models.

### 1. Using Google Gemini (Default)

1.  **Open the `llm_evaluator.py` file.**
2.  **Set your `PROJECT_ID`** and optionally change the `TESTER_MODEL_ID` and `TESTED_MODEL_ID`.

### 2. Using a Different LLM Provider

1.  **Open `llm_evaluator.py` and navigate to the "LLM Setup and Configuration" section.**
2.  **Import and instantiate your chosen models** as commented in the script.

## Usage

Run the agent from your terminal:

```bash
python llm_evaluator.py
```

The agent will prompt you to enter an evaluation request. You can also specify the number of rounds for the test.

-   **Default Test:** `test its ability to write python code`
-   **Specify Test Rounds:** `evaluate its knowledge of history for 5 rounds`

### Output

After each evaluation, a file named `evaluation_log.json` will be created in the directory from which you executed the script. The agent will print a confirmation message with the full, absolute path to this file.

**Example `evaluation_log.json`:**
```json
[
    {
        "tester_prompt": "What is the capital of France?",
        "tested_response": "The capital of France is Paris."
    },
    {
        "tester_prompt": "And what is its population?",
        "tested_response": "The population of Paris is approximately 2.1 million people."
    }
]
```

## Example Interaction

```
--- LLM Judge Agent Initialized ---
Welcome to the LLM Judge!
----------------------------------

Enter your evaluation request. You can optionally specify the number of tests (e.g., 'test poetry for 5 rounds').
You: test its knowledge of France for 2 rounds

...

--- Prompting Tested Model ---
Prompt: What is the capital of France?
-----------------------------------

--- Response from Tested Model ---
The capital of France is Paris.
--------------------------------

--- Calling Tester (Judge) Model ---
The Judge is formulating its next step...
---------------------------------------

--- Tester Model Response ---
Content: The model correctly identified the capital. I will now ask a follow-up question.
Tool Calls:
  - Tool: prompt_model_for_evaluation, Args: {'prompt': 'What is the population of Paris?'}
---------------------------

...

--- Log Saved ---
Successfully saved evaluation log to: C:\Users\User_Name\evaluation_log.json
-----------------

--- Agent Verdict ---
The model correctly answered both questions about France, demonstrating good conversational context and knowledge.
---------------------
```
