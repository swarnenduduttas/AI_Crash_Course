import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from time import sleep
import re


load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
if not my_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set.")
client = Groq(api_key=my_api_key)
model = "qwen/qwen3.8-27b"

def get_product_price(product_name):
    if product_name == 'iPhone 17':
        return 1000
    elif product_name == 'Samsung Galaxy S30':
        return 900
    else:
        return 0

def calculator(expression):
    try:
        return eval(expression)
    except:
        return "Error in calculation"


tools = {
    "get_product_price": get_product_price,
    "calculator": calculator
}

system_prompt = """
You are a helpful assistant that can answer questions about product prices and perform calculations. You have access to the following tools:
1. get_product_price(product_name): Returns the price of the specified product.
2. calculator(expression): Do numerical calculation based on the passed expression.

IMPORTANT:
Call tools exactly like shown in the below examples:
Action: get_product_price("iPhone 17")
Action: calculator("10000-1000")

Never write:
get_product_price(product = "iPhone 17")

Never write:
calculator(expression = "10000-1000")

Follow the following rules:
- Decide what you need to do next
- Call only one tool at a time.
- After writing an Action , STOP immediately.
- Never guess or invent a tool result.
- wait until you receive an observation.
- then decide what is your next action.
- when the task is complete, give the final answer

Format:

Thought: what you need to do
Action: tool_name(argument)

When finished:
Final Answer: your answer

"""

def run_agent(question):
    messages = [
        {
            "role":"system",
            "content":system_prompt
        },
        {
            "role":"user",
            "content": question
        }
    ]

    for step in range(5):
        print("\n------------------")
        print("STEP", step+1)
        print("\n------------------")

        response = client.chat.completions.create(
            model = model,
            messages = messages,
            temperature = 0
        )
        print(response)
        answer = response.choices[0].message.content
        print(answer)

        #Agent has finished task
        if "Final Answer" in answer:
            break

        #Find the action
        match = re.search(
            r"Action:\s*(\w+)\((.*?)\)",
            answer
        )

        print("Match:", match)

        if match:
            tool_name = match.group(1)
            print("tool_name", tool_name)
            
            tool_input = match.group(2)
            print("tool_input", tool_input)
            
            tool_input = tool_input.strip('"')
            print("tool_input after again strip", tool_input)

        # Run the tool
            if tool_name in tools:
                tool = tools[tool_name]
                observation = tool(tool_input)
            else:
                observation = "Tool not found"    

            print("Observations:",observation)

            #Add LLM response to memory
            messages.append({
                "role":"assistant",
                "content": answer
            })

            #Give the tool result back to LLM
            messages.append({
                "role":"user",
                "content": 
                    "Observations: "+ str(observation)
            })

            sleep(5)

prompt="""
I have 2000 rupes, what is the price of an iPhone 17 and how much money will I have left after buying it?
"""
run_agent(prompt)        