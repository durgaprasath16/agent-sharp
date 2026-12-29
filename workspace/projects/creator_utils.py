"""Starter creator utility inside the ForgePilot workspace."""

from dataclasses import dataclass


@dataclass
class VideoIdea:
    title: str
    hook: str
    format: str = "shorts"


def estimate_reading_seconds(script_text: str, words_per_minute: int = 155) -> float:
    """Estimate spoken narration duration for a script."""
    words = len(script_text.split())
    return round((words / max(1, words_per_minute)) * 60.0, 1)


if __name__ == "__main__":
    sample = "Stop editing repetitive Shorts by hand. Let your personal AI agent handle FFmpeg, captions, and code."
    print(f"Estimated duration: {estimate_reading_seconds(sample)}s")
