from dotenv import load_dotenv
import json
from datetime import datetime, timezone
from pathlib import Path
from playwright.async_api import async_playwright
import time
import asyncio
import os
from openai import OpenAI

load_dotenv()

# Logging ------
LOG_FILE = Path("logs/agent_log.jsonl")

LOG_FILE.parent.mkdir(exist_ok=True)

def log_event(event):
    event["timestamp"] = datetime.now(timezone.utc).isoformat()

    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(event) + "\n")   

async def observe(page):

    buttons = await page.locator("button").all_inner_texts()

    status = await page.locator("#status").inner_text()

    return {
        "buttons": buttons,
        "status": status
    }

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def decide_action(observation):

    prompt = f"""
You are a browser automation agent.

Current UI state:
Buttons: {observation['buttons']}
Status text: {observation['status']}

Goal:
Click the correct button to make the status become "Success".

Return ONLY one command in this format:
click:<button text>
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()

async def execute_action(page, action):

    if not action.startswith("click:"):
        raise ValueError(f"Unknown action: {action}")

    button_text = action.split("click:")[1]

    await page.get_by_role("button", name=button_text).click()

async def validate(page):
    status = await page.locator("#status").inner_text()

    return status == "Success"


# Observe UI → Convert UI (compact textual state) → LLM decides action/button → Execute action → Validate result → Log everything
async def main(test_file_name):
    html_path = Path(__file__).resolve().parents[1] / test_file_name

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page()
        await page.goto(f"file://{html_path}")

        observation = await observe(page)
        log_event({"phase" : "observe", "observation" : observation})
        print(observation)
        await page.screenshot(path=f"logs/beginning_state_{test_file_name}.png")



        start_plan = time.time()
        action = decide_action(observation)
        planning_latency = time.time() - start_plan
        log_event({"phase": "plan", "action": action, "latency_seconds": planning_latency})
        print("Planned Action:", action)

        start_exec = time.time()
        try:
            await execute_action(page, action)
            execution_success = True
        except Exception as e:
            execution_success = False
            log_event({"phase": "execution_error", "error": str(e)})
        execution_latency = time.time() - start_exec
        log_event({"phase": "execute", "success": execution_success, "latency_seconds": execution_latency})

        success = await validate(page)
        log_event({"phase": "validate", "success": success})
        print("Validation Success:", success)
        await page.screenshot(path=f"logs/final_state_{test_file_name}.png")


        await browser.close()

asyncio.run(main("test_page.html"))
asyncio.run(main("test_page_alternative.html"))





