from openai import OpenAI
from dotenv import load_dotenv
import requests
import pyttsx3
import base64
import whisper  # This is the line that defines the 'whisper' name
import os

# Initialize the client
load_dotenv() # This loads the variables from .env
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


ffmpeg_path = r"C:\ffmpeg\ffmpeg-2025-12-31-git-38e89fe502-full_build\bin"
os.environ["PATH"] += os.pathsep + ffmpeg_path

# Load the model once at startup to save time
stt_model = whisper.load_model("base")


def speech_to_text(audio_binary):
    temp_filename = "temp_audio.wav"
    with open(temp_filename, "wb") as f:
        f.write(audio_binary)

    # Transcribe - explicitly setting fp16=False for CPU stability
    result = stt_model.transcribe(temp_filename, fp16=False)
    text = result.get("text", "").strip()

    # Clean up temp file
    if os.path.exists(temp_filename):
        os.remove(temp_filename)

    print('Recognized text:', text)
    return text if text else "null"


def text_to_speech(text, voice=""):
    # This creates a local audio file that we then encode to send to the frontend
    engine = pyttsx3.init()
    output_file = "response.wav"
    engine.save_to_file(text, output_file)
    engine.runAndWait()

    with open(output_file, "rb") as audio_file:
        audio_content = audio_file.read()

    # Clean up
    os.remove(output_file)
    return audio_content


def openai_process_message(user_message):
    prompt = "Act like a personal assistant. Keep responses concise - 2 to 3 sentences maximum."

    openai_response = client.chat.completions.create(
        model="gpt-3.5-turbo",  # Or gpt-4o if you're feeling fancy
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": user_message}
        ],
        max_tokens=100
    )

    response_text = openai_response.choices[0].message.content
    return response_text
