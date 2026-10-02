from pywinauto import Application, Desktop
from datetime import datetime, timezone
from pathlib import Path
import json
import time
import mss
from PIL import Image
import os
from dotenv import load_dotenv

from openai import OpenAI
# --------------------- this version flow: UIA tree → LLM → action selection → pywinauto
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

LOG_FILE = Path("logs/calculator_llm_log.jsonl")
LOG_FILE.parent.mkdir(exist_ok=True)

def log_event(event):
    event["timestamp"] = datetime.now(timezone.utc).isoformat()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def save_screenshot(name):
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        shot = sct.grab(monitor)

        img = Image.frombytes("RGB", shot.size, shot.rgb)
        img.save(f"logs/{name}.png")


def observe(window):
    expr = ""
    expr2 = ""

    try:
        # direct UIA match
        expr = window.child_window(
            auto_id="CalculatorExpression"
        ).window_text()

    except Exception:
        try:
            # fallback: search by title contains
            expr = window.child_window(
                title_re=".*Ausdruck.*|.*expression.*",
                control_type="Text"
            ).window_text()
        except Exception:
            expr = ""     
    try:
        expr2 = window.child_window(
            auto_id="CalculatorResults",
            control_type="Text"
        ).window_text()
    except Exception:
        expr2 = ""

    return {
        "expression" : expr,
        "expression part 2": expr2  
    }


def build_state(observation):
    return {
        "expression line": observation["expression"],
        "expression part 2": observation["expression part 2"],
        "actions": [
            "click(num0Button)",
            "click(num1Button)",
            "click(num2Button)",
            "click(num3Button)",
            "click(num4Button)",
            "click(num5Button)",
            "click(num6Button)",
            "click(num7Button)",
            "click(num8Button)",
            "click(num9Button)",
            "click(plusButton)",
            "click(minusButton)",
            "click(multiplyButton)",
            "click(divideButton)",
            "click(equalButton)"
        ]
    }

def decide(state, task="Compute 1 + 2"):

    prompt = f"""
You control a Windows Calculator via accessibility tree.
You can click one of the following buttons to solve this calculation

TASK:
{task}

CURRENT STATE:
{json.dumps(state, indent=2)}

Return ONLY the next action.
Example:
click(num1Button)
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a precise UI automation agent."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )
    print(prompt)
    return response.choices[0].message.content.strip()


def act(window, action):

    action = action.replace("click(", "").replace(")", "")

    window.child_window(
        auto_id=action,
        control_type="Button"
    ).click_input()


def validate(window):
    try:
        result = window.child_window(
            auto_id="CalculatorResults",
            control_type="Text"
        ).window_text()
        return "7" in result
    except:
        return False


def main():
    task = "Compute 1 + 2"
    app = Application(backend="uia").start("calc.exe")

    time.sleep(2)

    desktop = Desktop(backend="uia")

    # grap the calculator for german or english version
    window = desktop.window(title_re=".*(Calculator|Rechner).*")

    window.set_focus()

    save_screenshot("start_calculator")

    for step in range(10):

        observation = observe(window)
        state = build_state(observation)

        log_event({
        "phase": "observe",
        "observation": observation
        })

        action = decide(state, task)

        print(f"[STEP {step}] ACTION:", action)

        log_event({
            "phase": "decide",
            "step": step,
            "action": action
        })

        act(window, action)

        save_screenshot(f"step_{step}")

        if validate(window):
            log_event({
                "phase": "success",
                "step": step
            })
            print("DONE SUCCESSFULLY")
            break

    print("FAILED: max steps reached")

    success = validate(window)

    log_event({
        "phase": "validate",
        "success": success
    })

    print("SUCCESS:", success)

    save_screenshot("final")


if __name__ == "__main__":
    main()