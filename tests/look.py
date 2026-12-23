"""Drive one 3dit page in Chrome for bin/look: press every control, picture every side."""

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from playwright.sync_api import Page, sync_playwright

WINDOW = {"width": 1200, "height": 800}
SHARPNESS = 2  # screen pixels per page pixel
LOAD_MS = 60_000
SETTLE_MS = 700
POSE_MS = 1500  # long enough for a pose to blend in
# Positive angles show the character's left side, or a photo from its right.
FIGURE_ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
PHOTO_ANGLES = (-30, -10, 0, 10, 30)  # the page stops at its own limit
CLOSE_ANGLES = (-90, -45, 0, 45, 90)
FACE_HEIGHT = 0.16  # the head's place in the stage, from the top
ZOOM_STEPS = 12
# Parts of the stage worth keeping, as left, top, right, bottom fractions.
WHOLE = (0.0, 0.0, 1.0, 1.0)
BODY = (0.25, 0.0, 0.75, 1.0)
HEAD = (0.33, 0.0, 0.67, 0.4)
HANDS = (0.25, 0.4, 0.75, 0.66)

# Each visible label and its keys, as (label, keys, offset between their centers in pixels).
SHORTCUTS = """() => {
  const seen = [...document.querySelectorAll('.controls > *')]
    .filter(e => getComputedStyle(e).display !== 'none');
  const mid = e => { const r = e.getBoundingClientRect(); return r.top + r.height / 2; };
  const rows = [];
  for (let i = 0; i < seen.length; i += 2) {
    const [dt, dd] = [seen[i], seen[i + 1]];
    const paired = dt.tagName === 'DT' && dd?.tagName === 'DD';
    rows.push([dt.textContent, dd?.textContent ?? '', paired ? Math.abs(mid(dt) - mid(dd)) : 999]);
  }
  return rows;
}"""


class Checks:
    def __init__(self) -> None:
        self.failed = 0

    def that(self, ok: bool, what: str) -> None:
        self.failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {what}")


def pressed(page: Page, selector: str) -> bool:
    return page.locator(selector).get_attribute("aria-pressed") == "true"


def turn(page: Page, degrees: float) -> None:
    """Start from the front, then drag. A drag as long as the stage is tall is a full turn."""
    page.keyboard.press("r")
    box = page.locator(".stage canvas").bounding_box()
    assert box is not None
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x - box["height"] * degrees / 360, y, steps=12)
    page.mouse.up()
    page.wait_for_timeout(SETTLE_MS)


def shot(page: Page, part: tuple[float, float, float, float] = WHOLE) -> Image.Image:
    image = Image.open(io.BytesIO(page.locator(".stage").screenshot())).convert("RGB")
    (w, h), (left, top, right, bottom) = image.size, part
    return image.crop((round(left * w), round(top * h), round(right * w), round(bottom * h)))


def save_grid(
    shots: list[tuple[str, Image.Image]], path: Path, columns: int, scale: float = 0.5
) -> None:
    w, h = (round(side * scale) for side in shots[0][1].size)
    rows = -(-len(shots) // columns)
    grid = Image.new("RGB", (w * columns, h * rows))
    draw = ImageDraw.Draw(grid)
    for i, (name, image) in enumerate(shots):
        x, y = i % columns * w, i // columns * h
        grid.paste(image.resize((w, h), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 8, y + 6), name, fill="white", font_size=20, stroke_width=2, stroke_fill=0)
    grid.save(path)
    print(f"saved {path}")


def check_controls(page: Page, checks: Checks, figure: bool) -> None:
    for label, keys, offset in page.evaluate(SHORTCUTS):
        checks.that(offset < 4, f"shortcut row: {label} = {keys}")
    page.keyboard.press("o")
    checks.that(pressed(page, "#show-original"), "O shows the original")
    page.keyboard.press("o")
    checks.that(pressed(page, "#show-3d"), "O again shows the 3D view")
    page.click("#show-original")
    checks.that(page.locator(".stage img").is_visible(), "Original button shows the picture")
    page.click("#show-3d")
    checks.that(not page.locator(".stage img").is_visible(), "3D button hides the picture")
    page.keyboard.press("p")
    checks.that(not page.locator("#panel").is_visible(), "P hides the panel")
    page.click("#reopen")
    checks.that(page.locator("#panel").is_visible(), "reopen button shows the panel")
    page.click("#collapse")
    checks.that(not page.locator("#panel").is_visible(), "collapse button hides the panel")
    page.keyboard.press("p")
    checks.that(page.locator("#panel").is_visible(), "P shows the panel")

    front = shot(page)
    turn(page, 30)
    checks.that(shot(page) != front, "dragging turns the view")
    if not figure:
        return
    look = page.locator("#look")
    before = look.get_attribute("aria-checked")
    look.click()
    checks.that(look.get_attribute("aria-checked") != before, "Look at me switches")
    look.click()
    page.click("#still")
    checks.that(pressed(page, "#still"), "Still button works")
    page.keyboard.press("m")
    checks.that(not pressed(page, "#still"), "M plays the next motion")
    page.keyboard.press("r")
    checks.that(pressed(page, "#idle"), "R returns to idle")


def picture_figure(page: Page, checks: Checks, out: Path) -> None:
    turn(page, 0)
    poses = []
    chips = page.locator(".chip")
    for i in range(chips.count()):
        chip = chips.nth(i)
        chip.click()
        page.wait_for_timeout(POSE_MS)
        name = chip.text_content()
        checks.that(chip.get_attribute("aria-pressed") == "true", f"plays {name}")
        poses.append((name or "", shot(page, BODY)))
    save_grid(poses, out / "poses.png", columns=3)

    def still(degrees: float) -> None:
        turn(page, degrees)  # R inside turn() goes back to idle
        page.click("#still")
        page.wait_for_timeout(SETTLE_MS)

    page.click("#look")  # off, or the head turns to the camera and hides its sides
    views = []
    for degrees in FIGURE_ANGLES:
        still(degrees)
        views.append((f"{degrees}", shot(page, BODY)))
    save_grid(views, out / "views.png", columns=4)

    faces, hands = [], []
    for degrees in CLOSE_ANGLES:
        still(degrees)
        hands.append((f"{degrees}", shot(page, HANDS)))
        box = page.locator(".stage canvas").bounding_box()
        assert box is not None
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] * FACE_HEIGHT)
        for _ in range(ZOOM_STEPS):
            page.mouse.wheel(0, -120)
            page.wait_for_timeout(30)
        page.wait_for_timeout(SETTLE_MS)
        faces.append((f"{degrees}", shot(page, HEAD)))
    save_grid(faces, out / "face.png", columns=3, scale=1)
    save_grid(hands, out / "hands.png", columns=2, scale=1)


def main(page_path: str, out: Path) -> int:
    checks = Checks()
    problems: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", args=["--use-angle=metal", "--enable-gpu"])
        page = browser.new_page(viewport=WINDOW, device_scale_factor=SHARPNESS)
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.on(
            "console",
            lambda m: problems.append(m.text) if m.type in ("error", "warning") else None,
        )
        page.goto(Path(page_path).as_uri())
        page.locator("#status").wait_for(state="hidden", timeout=LOAD_MS)
        page.wait_for_timeout(POSE_MS)
        figure = page.locator("#motion").is_visible()
        print(f"{'character' if figure else 'photo'} page: {page_path}")
        check_controls(page, checks, figure)
        if figure:
            picture_figure(page, checks, out)
        else:
            views = []
            for degrees in PHOTO_ANGLES:
                turn(page, degrees)
                views.append((f"{degrees}", shot(page)))
            save_grid(views, out / "views.png", columns=3, scale=0.3)
        browser.close()
    checks.that(not problems, "no browser errors" + "".join(f"\n      {x[:300]}" for x in problems))
    return 1 if checks.failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2])))
