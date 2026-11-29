"""Run the academic coin and banknote detection prototype."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from image_processing.detect import detect_objects, detect_overlaps


ROOT = Path(__file__).resolve().parent


def resolve_path(path: Path) -> Path:
    """Resolve relative paths from the repository root."""
    return path if path.is_absolute() else ROOT / path


def print_summary(detections: list[dict], overlaps: list[list[dict]]) -> None:
    coins = [item for item in detections if item["type"] == "coin"]
    banknotes = [item for item in detections if item["type"] == "banknote"]
    total = sum(item["value"] for item in detections)

    print("\n--- Detection summary ---")
    print(f"Coins detected       : {len(coins)}")
    print(f"Banknotes detected   : {len(banknotes)}")
    print(f"Estimated total      : {total} DZD")

    if overlaps:
        print("\nOverlapping groups:")
        for number, group in enumerate(overlaps, start=1):
            group_total = sum(item["value"] for item in group)
            print(
                f"  Group {number}: {len(group)} objects, "
                f"estimated total = {group_total} DZD"
            )
    else:
        print("\nNo overlapping groups detected.")


def annotate_image(image: np.ndarray, detections: list[dict]) -> np.ndarray:
    result = image.copy()
    for item in detections:
        x, y, width, height = item["bbox"]
        color = (40, 180, 40) if item["type"] == "coin" else (30, 130, 230)
        label = f"{item['type']} - {item['value']} DZD"
        cv2.rectangle(result, (x, y), (x + width, y + height), color, 2)
        cv2.putText(
            result,
            label,
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return result


def show_interactive_window(
    image: np.ndarray,
    annotated: np.ndarray,
    detections: list[dict],
    overlaps: list[list[dict]],
) -> None:
    dimmed = cv2.convertScaleAbs(image, alpha=0.2)

    def click_event(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        for item in detections:
            x0, y0, width, height = item["bbox"]
            if x0 <= x < x0 + width and y0 <= y < y0 + height:
                print(
                    f"Selected: {item['type']} — "
                    f"estimated value: {item['value']} DZD"
                )
                for group_number, group in enumerate(overlaps, start=1):
                    if item in group:
                        group_value = sum(obj["value"] for obj in group)
                        print(
                            f"Overlap group {group_number}: {len(group)} objects, "
                            f"estimated total: {group_value} DZD"
                        )
                        break

                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                cv2.drawContours(mask, [item["contour"]], -1, 255, -1)
                foreground = cv2.bitwise_and(image, image, mask=mask)
                background_mask = cv2.bitwise_not(mask)
                background = cv2.bitwise_and(dimmed, dimmed, mask=background_mask)
                focused = cv2.add(foreground, background)
                cv2.imshow("Selected object", focused)
                return

        print(f"No detected object at position ({x}, {y}).")

    cv2.namedWindow("Coin and banknote detection", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Coin and banknote detection", click_event)
    cv2.imshow("Coin and banknote detection", annotated)
    print("\nClick on a detected object to highlight it. Press any key to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect coins and banknotes in an image (academic prototype)."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("data/money.jpg"),
        help="Input image path (default: data/money.jpg).",
    )
    parser.add_argument(
        "--save",
        type=Path,
        help="Optional path where the annotated image will be saved.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run without opening an OpenCV window (useful on headless systems).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = resolve_path(args.image)
    image = cv2.imread(str(image_path))

    if image is None:
        raise SystemExit(
            f"Error: could not read image '{image_path}'. "
            "Check the path and image format."
        )

    detections = detect_objects(image)
    overlaps = detect_overlaps(detections)
    print_summary(detections, overlaps)
    annotated = annotate_image(image, detections)

    if args.save:
        output_path = resolve_path(args.save)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), annotated):
            raise SystemExit(f"Error: could not save output to '{output_path}'.")
        print(f"\nAnnotated image saved to: {output_path}")

    if not args.no_display:
        show_interactive_window(image, annotated, detections, overlaps)


if __name__ == "__main__":
    main()
