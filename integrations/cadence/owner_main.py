"""Independent E1 process. Only the registered, guard-selected package may start."""
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

CODE = Path(__file__).resolve().parent
MANIFEST = CODE.parent / 'voice-model.json'
ENDPOINTS = Path(os.environ['LOCALAPPDATA']) / 'KevFLIX' / 'cadence'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify():
    reg = json.loads((ENDPOINTS / 'resident-v2.json').read_bytes().decode('utf-8-sig'))
    config = json.loads(Path(reg['config']).read_bytes().decode('utf-8-sig'))
    sha = digest(MANIFEST)
    if Path(reg['manifest']) != MANIFEST or reg['sha256'] != sha or not any(
        entry['id'] == 'voxcpm2' and Path(entry['manifest']) == MANIFEST and entry['sha256'] == sha
        for entry in config['voiceModels']['approved']
    ):
        raise ValueError('Inactive voice package')
    voice = json.loads(MANIFEST.read_bytes())
    if Path(voice['codeDirectory']) != CODE or voice['worker'] != 'sem-cadence-q8':
        raise ValueError('Voice package identity changed')
    data = Path(voice['dataDirectory'])
    files = {(f['root'],f['path']): f['sha256'] for f in voice['files']}
    for source in CODE.glob('*.py'):
        if digest(source) != files['code',source.name]:
            raise ValueError('Unverified service file')
    q8 = data / 'nano-voxcpm2'
    for name in ('q8_native.py','q8_delivery.py','q8-native-manifest.json'):
        if digest(q8/name) != files['data','nano-voxcpm2/'+name]:
            raise ValueError('Unverified native module')
    return voice, q8


def main():
    voice, q8 = verify()
    sys.path[:0] = [str(CODE),str(q8)]
    import cadence_wire as wire
    import cadence_movie as movie
    from resident_e1 import Owner
    from shared_cadence import SharedQ8Engine, capacity_for
    import custom_speak
    from q8_delivery import request_delivery

    native_file = q8 / 'q8-native-manifest.json'
    native = json.loads(native_file.read_bytes())
    shared = voice['sharedModel']
    if (shared['sha256'] != wire.E1 or native['modelSha256'] != wire.E1
            or Path(native['model']).resolve() != Path(shared['path']).resolve()):
        raise ValueError('Wrong E1 checkpoint')
    try:
        port, _, _ = wire.discover(wire.endpoint())
    except FileNotFoundError:
        pass
    else:
        with socket.socket() as probe:
            probe.settimeout(.25)
            if probe.connect_ex(('127.0.0.1',port)) == 0:
                raise RuntimeError('A legacy voice worker is still present')

    def load():
        # SharedQ8Engine verifies the GGUF and native library hashes before loading.
        engine = SharedQ8Engine(native_file, slots=8, backend='cuda', threads=4)
        engine.model_sha256 = native['modelSha256']
        return engine

    def prepare_movie(meta, wav):
        return movie.Job(meta, *movie.prepare(meta, wav, native['referenceSha256']))

    def render_movie(engine, job, cancelled, emit):
        needed = capacity_for(len(job.samples), job.rate)
        if not any(n >= needed for n in engine.sessions):
            engine.session_for(capacity_for(160000,16000))
        return movie.render(engine, job, cancelled)

    def prepare_voice(meta, data):
        import numpy as np
        if set(meta) != {'model','text','delivery','plan','rate','channels','transcript'}:
            raise ValueError('Invalid voice request')
        rate, ch = meta['rate'], meta['channels']
        if (type(rate) is not int or not 8000 <= rate <= 192000 or type(ch) is not int
                or ch not in (1,2) or not data or len(data) % (4*ch) or len(data) > rate*ch*4*30):
            raise ValueError('Invalid voice format')
        pcm = np.frombuffer(data, dtype='<f4').reshape(-1,ch)
        if not np.isfinite(pcm).all():
            raise ValueError('Invalid voice samples')
        text, words, delivery = meta['text'], meta['transcript'], meta['delivery']
        if (not isinstance(text,str) or not 0 < len(text) <= 1500 or not isinstance(words,str)
                or '\0' in text or '\0' in words):
            raise ValueError('Invalid voice text')
        plan = meta['plan']
        if plan is None:
            request_delivery(text, delivery)
        else:
            plan = custom_speak.plan_for(dict(synthesis=plan['settings'],deliveryStyle=plan['direction']))
        return (pcm,rate,words), text, delivery, plan

    def render_voice(engine, request, cancelled, emit):
        reference, text, delivery, plan = request
        try:
            engine.use(reference, plan is None)
            if plan is None:
                engine.speak(text, emit, cancelled, delivery=delivery)
                applied = None
            else:
                applied = custom_speak.speak(engine,text,plan,emit,cancelled,delivery=delivery)
            return dict(status='ok', applied=applied), b''
        finally:
            engine.reference = engine.rate = engine.transcript = None

    paths = {'interactive': ENDPOINTS/'voice-v2.bin', 'movie': ENDPOINTS/'resident-v2.bin'}
    handlers = {'interactive': (prepare_voice, render_voice), 'movie': (prepare_movie,render_movie)}
    Owner(wire, paths, load, handlers).run(r'Local\KevFLIX-Cadence-E1-v2')


if __name__ == '__main__':
    main()
