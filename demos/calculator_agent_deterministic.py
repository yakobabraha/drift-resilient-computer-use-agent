from pywinauto import Application, Desktop
from datetime import datetime, timezone
from pathlib import Path
import json
import time
import mss
from PIL import Image

# --------------------- this version flow: UIA tree → hardcoded actions → pywinauto
LOG_FILE = Path("logs/calculator_accessibility_log.jsonl")
LOG_FILE.parent.mkdir(exist_ok=True)

def log_event(event):
    event["timestamp"] = datetime.now(timezone.utc).isoformat()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")



def save_screenshot(name):
    with mss.mss() as sct:
        monitor = sct.monitors[1]

        shot = sct.grab(monitor)

        img = Image.frombytes(
            "RGB",
            shot.size,
            shot.rgb
        )

        Path("logs").mkdir(exist_ok=True)
        img.save(f"logs/{name}.png")


def observe(window):
    """
    Extract a minimal "agent observation" from UI tree.
    """

    try:
        display = window.child_window(
            auto_id="CalculatorResults",
            control_type="Text"
        ).window_text()
    except Exception:
        display = "UNKNOWN"

    return {
        "display": display
    }



def act(window):
    """
    Hardcoded policy: 1 + 2 =
    """
    window.child_window(auto_id="num1Button", control_type="Button").click_input()
    window.child_window(auto_id="plusButton", control_type="Button").click_input()
    window.print_control_identifiers()
    window.child_window(auto_id="num2Button", control_type="Button").click_input()
    window.child_window(auto_id="equalButton", control_type="Button").click_input()



def validate(window):
    try:
        result = window.child_window(
            auto_id="CalculatorResults",
            control_type="Text"
        ).window_text()

        return "3" in result
    except Exception:
        return False


def main():

    app = Application(backend="uia").start("calc.exe")

    time.sleep(2)

    desktop = Desktop(backend="uia")

    # grap the calculator for german or english version
    window = desktop.window(title_re=".*(Calculator|Rechner).*")

    window.set_focus()

    observation = observe(window)

    log_event({
        "phase": "observe",
        "observation": observation
    })

    print("OBSERVE:", observation)

    save_screenshot("calc_begin")

    # DECIDE (deterministic) ----------------
    action = "1 + 2"

    log_event({
        "phase": "decide",
        "action": action
    })

    print("DECIDE:", action)

    # ACT ----------------
    start = time.time()
    act(window)
    latency = time.time() - start

    log_event({
        "phase": "act",
        "latency_seconds": latency
    })

    save_screenshot("calc_after_action")

    # VALIDATE ----------------
    success = validate(window)

    log_event({
        "phase": "validate",
        "success": success
    })

    print("SUCCESS:", success)

    save_screenshot("calc_final")

    window.close()


if __name__ == "__main__":
    main()