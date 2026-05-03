from pynput import keyboard
import time
import numpy as np
import os

keystrokes = []
last_time = None
press_times = {}
typed_text = ""

def on_press(key):
    global last_time, typed_text
    now = time.time()

    # Latencia entre teclas
    if last_time is not None:
        keystrokes.append(now - last_time)

    last_time = now
    press_times[key] = now

    try:
        # Mostrar tecla normal
        typed_text += key.char
        print(key.char, end="", flush=True)
    except AttributeError:
        # Manejar teclas especiales
        if key == keyboard.Key.space:
            typed_text += " "
            print(" ", end="", flush=True)
        elif key == keyboard.Key.backspace:
            typed_text = typed_text[:-1]
            print("\b \b", end="", flush=True)

def on_release(key):
    # Dwell time
    if key in press_times:
        dwell = time.time() - press_times[key]
        keystrokes.append(dwell)

    if key == keyboard.Key.enter:
        print("\n\nCaptura finalizada.")
        return False

print("\nEscribe la MISMA frase cada vez y presiona ENTER:\n")

with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
    listener.join()

# Guardar sesión
session_id = int(time.time())
file_path = f"data/sessions/session_{session_id}.npy"

np.save(file_path, keystrokes)

print(f"\nSesión guardada en {file_path}")
print(f"Longitud de features capturadas: {len(keystrokes)}")