import asyncio
import json
from openai import OpenAI
from playwright.async_api import async_playwright

from dotenv import load_dotenv
import os

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

TASK = "Calculate 1 + 2"


# OBSERVE DISPLAY STATE (sciInPut = expression so far, sciOutPut = result)
async def get_calculator_display(page):
    try:
        input_val = await page.locator("#sciInPut").text_content()
        output_val = await page.locator("#sciOutPut").text_content()
        return {
            "expression": (input_val or "").strip().replace("\xa0", ""),
            "result": (output_val or "").strip().replace("\xa0", ""),
        }
    except Exception:
        return {"expression": "", "result": ""}


# DOM -> PAM
async def build_pam(page, task):

    elements = await page.evaluate("""
() => {
    const isVisible = (el) => {
        const style = window.getComputedStyle(el);
        return style.display !== 'none' &&
               style.visibility !== 'hidden' &&
               el.offsetParent !== null;
    };

    const nodes = document.querySelectorAll('*');
    const result = [];

    const cssPath = (el) => {
        const path = [];
        while (el && el.nodeType === Node.ELEMENT_NODE) {
            let selector = el.tagName.toLowerCase();
            if (el.id) {
                selector += '#' + CSS.escape(el.id);
                path.unshift(selector);
                break;
            } else {
                let sib = el, nth = 1;
                while (sib = sib.previousElementSibling) {
                    if (sib.tagName === el.tagName) nth++;
                }
                selector += `:nth-of-type(${nth})`;
            }
            path.unshift(selector);
            el = el.parentElement;
        }
        return path.join(' > ');
    };

    nodes.forEach(el => {

        if (!isVisible(el)) return;

        const onclick = el.getAttribute('onclick');
        const role = el.getAttribute('role');
        const text = (el.innerText || el.value || '').trim();

        const looksClickable =
            role === 'button' ||
            onclick ||
            el.tagName === 'BUTTON' ||
            el.tagName === 'A' ||
            el.tagName === 'INPUT' && (el.type === 'button' || el.type === 'submit') ||
            el.style.cursor === 'pointer';

        if (!looksClickable) return;

        if (text.length === 0 || text.length > 30) return;

        result.push({
            tag: el.tagName,
            text: text,
            onclick: onclick,
            selector: cssPath(el)
        });
    });

    return result;
}
""")

    # TASK-AWARE PRUNING (rule-based, no small LLM yet)

    pruned = []

    for el in elements:
        label = (el.get("text") or "").strip()

        if not label:
            continue

        # keep numeric + operator chars
        if any(ch.isdigit() for ch in label):
            pruned.append(el)
            continue

        if label in {"+", "-", "−", "=", "×", "÷", "(", ")", "%", "."}:
            pruned.append(el)
            continue

        if len(label) <= 3:
            pruned.append(el)
            continue

    affordances = []
    for el in pruned:
        affordances.append({
            "id": len(affordances),
            "label": el["text"].strip(),
            "selector": el["selector"],
            "tag": el["tag"],
        })

    print("PRUNED AFFORDANCES:")
    for a in affordances[:30]:
        print(a)

    display = await get_calculator_display(page)

    return {
        "task": task,
        "display": display,
        "affordances": affordances
    }


# LLM
async def decide(task, pam, history):

    # only show id+label to the model, selector stays internal binding info
    visible_affordances = [
        {"id": a["id"], "label": a["label"]} for a in pam["affordances"]
    ]

    prompt = f"""
You are a web agent operating a calculator.

TASK:
{task}

CURRENT DISPLAY STATE:
expression so far: {pam['display']['expression']!r}
result: {pam['display']['result']!r}

AVAILABLE BUTTONS (each item has an "id" and a "label"):
{json.dumps(visible_affordances, indent=2)}

PREVIOUS ACTIONS:
{history}

Based on the CURRENT DISPLAY STATE, decide the SINGLE next button to press
to progress toward completing the TASK. Do not repeat a step that the
display state shows is already done.

Return EXACTLY ONE action and NOTHING ELSE - a single line, no explanation,
no extra text, no multiple lines.

The action must reference the button by its "id" field, in this format:
click:<id>

Example of a valid response (just one line like this):
click:7

Now return the single next action:
"""

    response = client.chat.completions.create(
        model="gpt-4o",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content":
                "You are a precise web automation agent. "
                "You always respond with exactly one line in the form click:<id>."
            },
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content.strip()


# ACTION EXECUTION
async def execute_action(page, action, pam):

    #take only the first line, in case the model returns more
    action = action.strip().splitlines()[0].strip()

    if not action.startswith("click:"):
        raise ValueError(f"Unknown action: {action}")

    id_str = action.split("click:", 1)[1].strip()

    try:
        affordance_id = int(id_str)
    except ValueError:
        raise ValueError(f"Invalid affordance id: {id_str!r} in action {action!r}")

    affordance = next(
        (a for a in pam["affordances"] if a["id"] == affordance_id),
        None
    )

    if affordance is None:
        raise ValueError(f"No affordance with id {affordance_id} in PAM")

    print(f"CLICK: id={affordance_id} label={affordance['label']!r} selector={affordance['selector']}")

    await page.locator(affordance["selector"]).click()


# AGENT LOOP
async def run_agent():

    async with async_playwright() as p:

        browser = await p.chromium.launch(
            headless=False
        )

        page = await browser.new_page()

        await page.goto(
            "https://www.calculator.net/"
        )

        await page.wait_for_timeout(5000)

        history = []

        for step in range(5):

            try:
                pam = await build_pam(page, TASK)
            except Exception as e:
                print("OBSERVE ERROR:", e)
                await page.wait_for_timeout(1000)
                continue

            print(f"\nSTEP {step}")
            print("DISPLAY:", pam["display"])

            action = await decide(
                TASK,
                pam,
                history
            )

            print("RAW MODEL OUTPUT:", action)

            history.append(action)

            try:
                await execute_action(page, action, pam)
            except Exception as e:
                print("EXECUTION ERROR:", e)
                await page.wait_for_timeout(1000)
                continue

            await page.wait_for_timeout(500)

            display = await get_calculator_display(page)
            print("NEW DISPLAY:", display)

            if display["result"] == "579":
                print("\nSUCCESS")
                break

        await page.wait_for_timeout(5000)

        await browser.close()


asyncio.run(run_agent())