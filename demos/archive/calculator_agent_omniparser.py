import mss
import numpy as np
import pyautogui
import torch
import json
import time
import os
from openai import OpenAI

from util.utils import (
    get_som_labeled_img,
    check_ocr_box,  
    get_caption_model_processor,
    get_yolo_model
)

# CONFIG
device = "cuda" if torch.cuda.is_available() else "cpu"

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# LOAD OMNIPARSER
yolo_model = get_yolo_model("weights/icon_detect/model.pt").to(device)

caption_model = get_caption_model_processor(
    model_name="florence2",
    model_name_or_path="weights/icon_caption_florence",
    device=device
)

# SCREEN
def capture():
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        img = np.array(sct.grab(monitor))
        return img[:, :, :3]

# OMNIPARSER
def parse(image):
    ocr_bbox_rslt, _ = check_ocr_box(
        image,
        display_img=False,
        output_bb_format="xyxy",
        use_paddleocr=True
    )

    text, ocr_bbox = ocr_bbox_rslt

    _, _, parsed = get_som_labeled_img(
        image,
        yolo_model,
        BOX_TRESHOLD=0.05,
        output_coord_in_ratio=True,
        ocr_bbox=ocr_bbox,
        caption_model_processor=caption_model,
        ocr_text=text,
        use_local_semantics=True
    )

    return parsed


def build_obs(parsed):
    obs = []
    for el in parsed:
        if el.get("content"):
            obs.append({
                "text": el["content"][:80],
                "bbox": el["bbox"]
            })
    return obs


def decide(obs, goal):
    prompt = f"""
You control a Windows Calculator.

Goal: {goal}

UI elements:
{json.dumps(obs, indent=2)}

Return JSON:
[
  {{"click": "text"}}
]

Only use existing UI text.
"""

    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return json.loads(res.choices[0].message.content)


def find(parsed, text):
    for el in parsed:
        if el.get("content") and text in el["content"]:
            return el["bbox"]
    return None

def click_bbox(bbox):
    x1, y1, x2, y2 = bbox
    x = int((x1 + x2) / 2 * 1920)
    y = int((y1 + y2) / 2 * 1080)
    pyautogui.click(x, y)


def run(goal="1 + 2 ="):
    max_steps = 5

    for step in range(max_steps):

        print(f"\n[STEP {step}] Goal: {goal}")

        screen = capture()
        parsed = parse(screen)
        obs = build_obs(parsed)

        actions = decide(obs, goal)

        print("LLM:", actions)

        for a in actions:
            key = a["click"]

            bbox = find(parsed, key)

            if bbox:
                click_bbox(bbox)
                print("clicked:", key)
            else:
                print("NOT FOUND:", key)

        time.sleep(1)


if __name__ == "__main__":
    run()