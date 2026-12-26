"""Browser entry point for Project Riko's 50K snapshot; no local models."""
import base64
import hmac
import json
import os
from pathlib import Path

import requests
import yaml
from flask import Flask, jsonify, request, send_file

ROOT = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((ROOT / 'character_config.yaml').read_text(encoding='utf-8'))
AVATAR = (ROOT / CONFIG['vrm_model']).resolve()
if not AVATAR.is_relative_to(ROOT) or AVATAR.suffix.lower() != '.vrm' or not AVATAR.is_file():
    raise RuntimeError('The vrm_model in character_config.yaml must point to a .vrm file in this repository.')

app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 4 * 1024 * 1024
GROQ_URL = 'https://api.groq.com/openai/v1'
AUDIO_NAMES = {'audio/webm': 'mic.webm', 'audio/ogg': 'mic.ogg',
               'audio/mp4': 'mic.m4a', 'audio/wav': 'mic.wav'}


def problem(text, status):
    return jsonify(error=text), status


class ProviderError(Exception):
    pass


def groq(path, label, **kwargs):
    try:
        result = requests.post(GROQ_URL + path, timeout=(5, 25), allow_redirects=False,
                               headers={'Authorization': 'Bearer ' + os.environ['GROQ_API_KEY']},
                               **kwargs)
    except requests.RequestException as exc:
        raise ProviderError(f'{label}: could not reach Groq. Wait a moment and retry.') from exc
    if not 200 <= result.status_code < 300:
        status = result.status_code
        app.logger.warning('%s: Groq returned HTTP %s', label, status)
        hints = {
            401: 'check your GROQ_API_KEY in Render.',
            403: 'check that your Groq project allows this model.',
            404: 'the model may no longer be available. Check the Groq model list.',
            429: 'your Groq limit was reached. Wait for it to reset; no need to upgrade.',
        }
        raise ProviderError(f'{label} ({status}): {hints.get(status, "try again or check the Groq console.")}')
    return result


@app.after_request
def privacy_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Referrer-Policy'] = 'no-referrer'
    if request.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.get('/')
def index():
    return send_file(ROOT / 'riko_cloud.html')


@app.get('/avatar.vrm')
def avatar():
    return send_file(AVATAR, mimetype='application/octet-stream', max_age=3600)


@app.errorhandler(413)
def too_big(_error):
    return problem('That recording is too large. Try a shorter one.', 413)


@app.post('/api/turn')
def turn():
    password = os.getenv('RIKO_PASSWORD', '')
    if len(password) < 20 or not os.getenv('GROQ_API_KEY'):
        return problem('Setup incomplete. Set GROQ_API_KEY and a RIKO_PASSWORD of at least 20 characters in Render.', 503)
    supplied = request.headers.get('Authorization', '')
    if not hmac.compare_digest(supplied.encode('utf-8'), ('Bearer ' + password).encode('utf-8')):
        return problem('Wrong Riko password. Enter the value of RIKO_PASSWORD, not your Groq key.', 401)
    audio = request.files.get('audio')
    text = request.form.get('text', '').strip()[:1200]
    try:
        if audio:
            name = AUDIO_NAMES.get(audio.mimetype)
            if not name:
                return problem('Unsupported recording format. Try Chrome, Edge, or typing below.', 400)
            data = groq('/audio/transcriptions', 'Microphone',
                        files={'file': (name, audio.stream, audio.mimetype)},
                        data={'model': 'whisper-large-v3-turbo', 'language': 'en'}).json()
            text = data.get('text', '').strip()[:1200]
        if not text:
            return problem('I didn’t catch anything. Try speaking again or type a message.', 400)
        try:
            recent = json.loads(request.form.get('history', '[]'))
        except ValueError:
            recent = []
        if not isinstance(recent, list):
            recent = []
        messages = [{'role': 'system', 'content': CONFIG['system_prompt'] +
                     '\nReply in English with plain spoken text, ideally one short sentence and under 190 characters.'}]
        for item in recent[-8:]:
            if (isinstance(item, dict) and item.get('role') in ('user', 'assistant')
                    and isinstance(item.get('content'), str)):
                messages.append({'role': item['role'], 'content': item['content'][:1200]})
        messages.append({'role': 'user', 'content': text})
        data = groq('/chat/completions', 'Chat', json={
            'model': 'openai/gpt-oss-20b', 'messages': messages,
            'reasoning_effort': 'low', 'include_reasoning': False,
            'max_completion_tokens': 768,
        }).json()
        raw_reply = data['choices'][0]['message'].get('content') or ''
        reply = ' '.join(raw_reply.split())
        if not reply:
            raise ProviderError('Chat returned an empty reply. Try again.')
    except ProviderError as exc:
        return problem(str(exc), 502)
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return problem('Unexpected reply from Groq. Try again in a moment.', 502)
    if len(reply) > 200:
        reply = (reply[:197].rsplit(' ', 1)[0] or reply[:197]) + '…'
    try:
        voice = groq('/audio/speech', 'Voice', json={
            'model': 'canopylabs/orpheus-v1-english', 'input': reply,
            'voice': os.getenv('RIKO_VOICE', 'hannah'), 'response_format': 'wav',
        })
        if voice.content[:4] != b'RIFF' or voice.content[8:12] != b'WAVE':
            raise ProviderError('Voice returned an unexpected audio format.')
        return jsonify(text=text, reply=reply, audio=base64.b64encode(voice.content).decode('ascii'))
    except ProviderError as exc:
        return jsonify(text=text, reply=reply, voice_error=str(exc))
