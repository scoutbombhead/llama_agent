import time

def stream_with_effect(text, speed=0.01):
    """Generator function for typewriter effect."""
    for char in text:
        yield char
        time.sleep(speed)