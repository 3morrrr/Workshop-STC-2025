import os
import tempfile
from groq import Groq
import dotenv
import streamlit as st
from scipy.io.wavfile import write
import numpy as np
import sounddevice as sd

# Load API key
dotenv.load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

fs = 16000  # Sample rate
speech_file_path = "answer.wav"

# --- Conversation history ---
if "history" not in st.session_state:
    st.session_state.history = [
        {"role": "system", "content": "You are an assistant who answers shortly."}
    ]

st.title("Voice Assistant with Groq 🎤")

st.write("Press the button, speak your question, then wait for the assistant's response.")

if st.button("Record Question"):
    duration = st.number_input("Duration (seconds)", min_value=1, max_value=20, value=5)
    
    st.info("Recording...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()
    
    st.success("Recording finished!")
    
    # Save question to temporary WAV
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        write(tmp_file.name, fs, recording)
        question_file = tmp_file.name
    
    # Play recorded question
    st.audio(question_file)
    
    # --- Transcribe user audio ---
    with open(question_file, "rb") as f:
        translation = client.audio.translations.create(
            file=(question_file, f.read()),
            model="whisper-large-v3",
            response_format="json",
            temperature=0.0,
        )
        question = translation.text
        st.write("**Question:**", question)
    
    # Add user message to history
    st.session_state.history.append({"role": "user", "content": question})
    
    # --- Generate assistant response ---
    chat_completion = client.chat.completions.create(
        messages=st.session_state.history,
        model="llama-3.3-70b-versatile",
    )
    answer = chat_completion.choices[0].message.content
    st.write("**Answer:**", answer)
    
    # Add assistant reply to history
    st.session_state.history.append({"role": "assistant", "content": answer})
    
    # --- Convert answer to speech ---
    response = client.audio.speech.create(
        model="playai-tts",
        voice="Chip-PlayAI",
        input=answer,
        response_format="wav",
    )
    response.write_to_file(speech_file_path)
    
    # --- Play answer ---
    st.audio(speech_file_path)
