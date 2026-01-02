from flask import Flask, render_template, request, json
from flask_cors import CORS
import base64
import os
from worker import speech_to_text, text_to_speech, openai_process_message

app = Flask(__name__)
CORS(app)


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/speech-to-text', methods=['POST'])
def speech_to_text_route():
    audio_binary = request.data
    text = speech_to_text(audio_binary)
    return app.response_class(
        response=json.dumps({'text': text}),
        status=200,
        mimetype='application/json'
    )


@app.route('/process-message', methods=['POST'])
def process_message_route():
    user_message = request.json['userMessage']
    voice = request.json.get('voice', 'default')

    # Get GPT response
    openai_response_text = openai_process_message(user_message)

    # Convert to speech
    openai_response_speech_binary = text_to_speech(openai_response_text, voice)

    # Base64 encode for JSON transport
    openai_response_speech = base64.b64encode(openai_response_speech_binary).decode('utf-8')

    return app.response_class(
        response=json.dumps({
            "openaiResponseText": openai_response_text,
            "openaiResponseSpeech": openai_response_speech
        }),
        status=200,
        mimetype='application/json'
    )


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8000, debug=True)