import os
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write
from playsound3 import playsound
from groq import Groq
import dotenv
import keyboard

# Load API key
dotenv.load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

fs = 16000  # Sample rate
filename = "question.wav"
speech_file_path = "answer.wav"

# --- Conversation history ---
history = [
    {"role": "system", "content": "You are an assistant who answers shortly."}
]

print("Ready! Press SPACE or Q to record, SPACE or Q again to stop. Press Q anytime to quit.")

while True:  # Infinite loop
    # --- Wait for SPACE or Q to start recording ---
    print("Waiting to start recording...")
    while True:
        event = keyboard.read_event()
        if event.event_type == keyboard.KEY_DOWN:
            if event.name == "q":
                print("Quit command detected. Exiting... 👋")
                exit(0)
            elif event.name == "space":
                break
    print("Recording started! 🎤 Press SPACE or Q again to stop.")

    # --- Recording ---
    recording = []
    stream = sd.InputStream(samplerate=fs, channels=1, dtype="int16")
    stream.start()

    while True:
        data, _ = stream.read(1024)
        recording.append(data)
        if keyboard.is_pressed("space") or keyboard.is_pressed("q"):
            break

    stream.stop()
    stream.close()

    # If Q was pressed during recording, exit
    if keyboard.is_pressed("q"):
        print("Quit command detected during recording. Exiting... 👋")
        exit(0)

    # Combine chunks into single array and save
    recording = np.concatenate(recording, axis=0)
    write(filename, fs, recording)
    print("Recording saved:", filename)

    # --- Step 1: Transcribe user audio ---
    with open(filename, "rb") as file:
        translation = client.audio.translations.create(
            file=(filename, file.read()),
            model="whisper-large-v3",
            response_format="json",
            temperature=0.0,
        )
        question = translation.text
        print("Question:", question)

    # If user says "exit" or "quit", break loop
    if question.strip().lower() in ["exit", "quit"]:
        print("Exit command detected in speech. Ending conversation... 👋")
        break

    # Add user message to history
    history.append({"role": "user", "content": question})

    # --- Step 2: Generate assistant response ---
    chat_completion = client.chat.completions.create(
        messages=history,
        model="llama-3.3-70b-versatile",
    )
    answer = chat_completion.choices[0].message.content
    print("Answer:", answer)

    # Add assistant reply to history
    history.append({"role": "assistant", "content": answer})

    # --- Step 3: Convert answer to speech ---
    response = client.audio.speech.create(
        model="playai-tts",
        voice="Chip-PlayAI",
        input=answer,
        response_format="wav",
    )
    response.write_to_file(speech_file_path)
    print("Answer audio saved:", speech_file_path)

    # --- Step 4: Play answer ---
    print("Playing answer... 🔊")
    playsound(speech_file_path)
    print("\n--- Conversation continues ---\n")
