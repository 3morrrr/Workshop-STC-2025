import os
import soundfile as sf
import sounddevice as sd
import simpleaudio as sa
import requests
import dotenv

dotenv.load_dotenv()

# Record audio
fs = 16000
seconds = 5
print("Recording...")
recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
sd.wait()
filename = "question.wav"
sf.write(filename, recording, fs)
print("Recording saved.")

# Transcribe audio (using Groq REST API instead of SDK if SDK fails)
with open(filename, "rb") as f:
    response = requests.post(
        "https://api.groq.com/openai/v1/audio/translations",
        headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
        files={"file": f},
        data={"model": "whisper-large-v3", "response_format": "json"}
    )
question = response.json().get("text", "")
print("Transcribed:", question)

# Get chat completion
chat_resp = requests.post(
    "https://api.groq.com/openai/v1/chat/completions",
    headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
    json={
        "model": "llama-3.3-70b-versatile",
        "messages": [
            {"role": "system", "content": "you are an assistant who answers shortly"},
            {"role": "user", "content": question}
        ]
    }
)
answer = chat_resp.json()["choices"][0]["message"]["content"]
print("Answer:", answer)

# Convert answer to speech
speech_resp = requests.post(
    "https://api.groq.com/openai/v1/audio/speech",
    headers={"Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}"},
    json={
        "model": "playai-tts",
        "voice": "Chip-PlayAI",
        "input": answer,
        "response_format": "wav"
    }
)

speech_file_path = "answer.wav"
with open(speech_file_path, "wb") as f:
    f.write(speech_resp.content)

# Play audio with simpleaudio
wave_obj = sa.WaveObject.from_wave_file(speech_file_path)
play_obj = wave_obj.play()
play_obj.wait_done()
