from dotenv import load_dotenv
import json
from datetime import datetime, timezone
from pathlib import Path
from playwright.async_api import async_playwright
import time
import asyncio

load_dotenv()

# Logging ------
LOG_FILE = Path("logs/agent_log.jsonl")

LOG_FILE.parent.mkdir(exist_ok=True)

def log_event(event):
    event["timestamp"] = datetime.now(timezone.utc).isoformat()

    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(event) + "\n")   

async def observe(page):
    button = await page.locator("#action-btn").inner_text()
    status = await page.locator("#status").inner_text()

    return {
        "button_text": button,
        "status": status
    }

async def click_button(page):
    await page.locator("#action-btn").click()

async def validate(page):
    status = await page.locator("#status").inner_text()

    return status == "Success"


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

        # hardcoded click in the determenistic implementation 
        action = "click_button"
        log_event({"phase": "decide", "action": action})
        print(action)

        start = time.time()
        await click_button(page)
        latency = time.time() - start
        log_event({"phase": "act", "latency_seconds": latency})

        
        success = await validate(page)
        log_event({"phase": "validate", "success": success})
        print("Validation Success:", success)
        await page.screenshot(path=f"logs/final_state_{test_file_name}.png")


        await browser.close()

asyncio.run(main("test_page.html"))
asyncio.run(main("test_page_alternative.html"))





