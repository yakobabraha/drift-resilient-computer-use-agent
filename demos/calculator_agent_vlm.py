from pywinauto import Application, Desktop
from openai import OpenAI
from dotenv import load_dotenv
from PIL import Image
import mss
import os
import time
import base64

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def screenshot():
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        shot = sct.grab(monitor)
        img = Image.frombytes("RGB", shot.size, shot.rgb)
        path = "screen.png"
        img.save(path)
        return path


def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")



def decide(image_b64, task):
    prompt = f"""
You are controlling the Windows Calculator.

TASK:
{task}

You will see a screenshot of the calculator.

Return ONLY one of the following actions:

click(num1Button)
click(num2Button)
click(plusButton)
click(minusButton)
click(divideButton)
click(multiplyButton)
click(equalButton)

Do NOT explain anything.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{image_b64}"
                        }
                    }
                ]
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()



def act(window, action):
    action = action.replace("click(", "").replace(")", "").strip()

    window.child_window(
        auto_id=action,
        control_type="Button"
    ).click_input()




def main():
    task = "Compute 1 + 2"

    app = Application(backend="uia").start("calc.exe")
    time.sleep(2)

    window = Desktop(backend="uia").window(title_re=".*(Calculator|Rechner).*")
    window.set_focus()

    for step in range(3):

        img_path = screenshot()
        img_b64 = encode_image(img_path)

        action = decide(img_b64, task)

        print(f"[STEP {step}] ACTION:", action)

        act(window, action)

        time.sleep(0.5)

    print("DONE")


if __name__ == "__main__":
    main()