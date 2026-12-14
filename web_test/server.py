"""Local-only browser interface for the actual Python inference pipeline."""
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import mimetypes
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, quote, unquote
import uuid
import webbrowser

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent / 'helmet_traffic'
DEMO = BASE.parent / 'chay_thu'
DEFAULT_GALLERY_BATCH = 'Trained'
GALLERY_BATCHES = {
    DEFAULT_GALLERY_BATCH: (PROJECT / 'datasets/traffic_yolo_diverse474_20261213/images/train',
                '474 ảnh hiện tại'),
}
RUNTIME = BASE / 'runtime'
RUNTIME.mkdir(exist_ok=True)
sys.path.insert(0, str(PROJECT))
os.environ.setdefault('YOLO_CONFIG_DIR', str(BASE / 'runtime/yolo-config'))
import torch
torch.set_num_threads(4)
from detector import Detector
from head_verification import VERIFICATION_THRESHOLD
from pipeline import process_folder, load_config, IMAGES, VIDEOS

INITIAL_CONFIG = load_config()
TRAINED_WEIGHTS = Path(INITIAL_CONFIG['weights'])
TRAINED = TRAINED_WEIGHTS.is_file()
WEIGHTS = TRAINED_WEIGHTS if TRAINED else DEMO / 'demo.pt'
DEFAULT_CONFIDENCE = INITIAL_CONFIG['confidence'] if TRAINED else .20
DEFAULT_THRESHOLDS = {'rider_bike': .20, 'no_helmet': .40 if TRAINED else DEFAULT_CONFIDENCE,
                      'helmet': DEFAULT_CONFIDENCE}
IMAGE_SIZE = INITIAL_CONFIG['imgsz'] if TRAINED else 320
MODEL = None
JOBS = {}
LOCK = threading.Lock()
POOL = ThreadPoolExecutor(max_workers=1)
PORT = int(os.environ.get('HELMET_WEB_PORT', '8765'))


def media_url(path):
    return '/media/' + quote(str(path.resolve().relative_to(BASE.parent.resolve())).replace('\\', '/'))


def browser_video(path, target=None):
    import imageio_ffmpeg
    target = target or path.with_name('browser.mp4')
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-y', '-loglevel', 'error',
                    '-i', str(path), '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24',
                    '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', str(target)], check=True, capture_output=True,
                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return target


def perform(job_id, source, thresholds):
    job = JOBS[job_id]
    job.update(state='running', message='Đang nhận diện bằng mô hình Python…')
    def log(message):
        with LOCK:
            job['message'] = message
            job['logs'].append(message)
    try:
        cfg = load_config()
        cfg.update(source=str(source), weights=str(WEIGHTS), output=str(RUNTIME/job_id/'results'),
                   confidence=min(thresholds.values()), confidence_thresholds=thresholds,
                   imgsz=IMAGE_SIZE, device='cpu')
        run, summary = process_folder(cfg, log=log, stop=job['stop'], detector=MODEL)
        summary['selected_thresholds'] = thresholds
        items = []
        for output in sorted((run/'media').rglob('annotated.*')):
            relative = output.parent.relative_to(run/'media')
            original = source / relative
            preview = output
            warning = ''
            if output.suffix == '.mp4':
                try:
                    preview = browser_video(output)
                except Exception as exc:
                    warning = 'Không đổi được định dạng phát trên trình duyệt; bạn có thể tải video.'
            original_url = f'/api/input/{job_id}/{len(items)}'
            if output.suffix == '.mp4' and original.suffix.lower() != '.mp4':
                try:
                    converted = browser_video(original,RUNTIME/job_id/f'original_{len(items)}.mp4')
                    original_url = media_url(converted)
                except Exception:
                    pass
            items.append({'name': job.get('display_name') or str(relative),
                          'type':'video' if output.suffix == '.mp4' else 'image',
                          'output':media_url(preview), 'original_index':len(items),
                          'original_url':original_url,'warning':warning,
                          'confidence': thresholds['no_helmet'],
                          'confidence_thresholds': thresholds,
                          'selected_thresholds': thresholds,
                          'image_details': summary['image_details'].get(str(relative))})
            job['originals'].append(original)
        with (run/'events.csv').open(encoding='utf-8-sig', newline='') as f:
            events = list(csv.DictReader(f))
        for row in events:
            row['evidence_url'] = media_url(run/row['evidence'])
            row['original_evidence_url'] = media_url(run/row['original_evidence'])
            row['annotated_evidence_url'] = media_url(run/row['annotated_evidence'])
        job.update(state='done', message='Đã dừng' if summary['cancelled'] else 'Đã xử lý xong',
                   summary=summary, items=items, events=events,
                   csv=media_url(run/'events.csv'), report=media_url(run/'summary.json'))
    except Exception as exc:
        job.update(state='error', message=str(exc))


def new_job(source, thresholds, display_name=None, job_id=None):
    job_id = job_id or uuid.uuid4().hex
    JOBS[job_id] = {'id':job_id, 'state':'queued', 'message':'Đang chờ xử lý…', 'logs':[],
                    'stop':threading.Event(), 'originals':[], 'display_name':display_name}
    POOL.submit(perform, job_id, source, thresholds)
    return {'id':job_id}


def local_file_job(path, thresholds):
    job_id = uuid.uuid4().hex
    folder = RUNTIME / job_id / 'input'
    folder.mkdir(parents=True)
    shutil.copy2(path, folder / path.name)
    return new_job(folder, thresholds, path.name, job_id)


def thresholds_from_query(query):
    legacy = float(query.get('confidence', [DEFAULT_CONFIDENCE])[0])
    thresholds = {key: float(query.get(key, [legacy])[0]) for key in DEFAULT_THRESHOLDS}
    if any(not .05 <= value <= .95 for value in thresholds.values()):
        raise ValueError('Mỗi ngưỡng phải nằm từ 0.05 đến 0.95')
    return thresholds


def gallery_image(relative):
    batch, _, name = relative.partition('/')
    if batch not in GALLERY_BATCHES or not name or any(char in name for char in '/\\:\0'):
        return None
    folder, _ = GALLERY_BATCHES[batch]
    try:
        path = (folder / name).resolve()
        parent = folder.parent.resolve() / folder.name
    except (OSError, RuntimeError, ValueError):
        return None
    if path.parent == parent and path.suffix.lower() == '.jpg' and path.is_file():
        return path
    return None


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def json_response(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def serve_file(self, path):
        if not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
        start, end = 0, size-1
        partial = False
        value = self.headers.get('Range', '')
        if value.startswith('bytes='):
            try:
                first, last = value[6:].split('-', 1)
                if first:
                    start, end = int(first), int(last) if last else end
                else:
                    start = max(0, size-int(last))
                end = min(end, size-1)
                if start > end or start < 0:
                    raise ValueError()
                partial = True
            except ValueError:
                self.send_error(416)
                return
        self.send_response(206 if partial else 200)
        self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        self.send_header('Content-Length', str(end-start+1))
        self.send_header('Accept-Ranges', 'bytes')
        if partial:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        try:
            with path.open('rb') as f:
                f.seek(start)
                remaining = end-start+1
                while remaining:
                    chunk = f.read(min(remaining, 1024*1024))
                    if not chunk: break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def do_GET(self):
        if self.headers.get('Host') not in {f'127.0.0.1:{PORT}', f'localhost:{PORT}'}:
            self.send_error(403)
            return
        parsed = urlparse(self.path)
        if parsed.path == '/':
            self.serve_file(BASE/'index.html')
        elif parsed.path == '/api/health':
            self.json_response({'ok': True, 'model': WEIGHTS.name, 'ready': MODEL is not None,
                                'trained': TRAINED, 'confidence': DEFAULT_CONFIDENCE,
                                'confidence_thresholds': DEFAULT_THRESHOLDS, 'imgsz': IMAGE_SIZE,
                                'verification_threshold': VERIFICATION_THRESHOLD if MODEL and MODEL.head_verifier else None})
        elif parsed.path == '/api/gallery':
            query = parse_qs(parsed.query)
            batch = query.get('batch', [DEFAULT_GALLERY_BATCH])[0]
            if batch not in GALLERY_BATCHES:
                self.json_response({'error': 'Không tìm thấy lô ảnh.'}, 404)
                return
            folder, _ = GALLERY_BATCHES[batch]
            images = []
            for path in sorted(folder.glob('*.jpg')):
                relative = f'{batch}/{path.name}'
                if gallery_image(relative):
                    images.append({'name': path.name, 'file': relative, 'kind': 'image',
                                   'url': '/api/gallery/image?file=' + quote(relative)})
            batches = [{'id': key, 'label': label} for key, (_, label) in GALLERY_BATCHES.items()]
            self.json_response({'batches': batches, 'images': images})
        elif parsed.path == '/api/gallery/image':
            path = gallery_image(parse_qs(parsed.query).get('file', [''])[0])
            if path:
                self.serve_file(path)
            else:
                self.send_error(404)
        elif parsed.path.startswith('/api/jobs/'):
            job = JOBS.get(parsed.path.rsplit('/',1)[-1])
            if not job:
                self.json_response({'error':'Không tìm thấy lượt chạy'},404)
            else:
                with LOCK:
                    result = {k:v for k,v in job.items() if k not in {'stop','originals'}}
                    result['logs'] = result['logs'][-8:]
                self.json_response(result)
        elif parsed.path.startswith('/api/input/'):
            try:
                _,_,_,job_id,index = parsed.path.split('/')
                path = JOBS[job_id]['originals'][int(index)]
                self.serve_file(path)
            except (KeyError,IndexError,ValueError):
                self.send_error(404)
        elif parsed.path.startswith('/media/'):
            path = (BASE.parent/unquote(parsed.path[len('/media/'):])).resolve()
            allowed = (RUNTIME.resolve(), DEMO.resolve())
            if any(path.is_relative_to(p) for p in allowed) and path.suffix.lower() in IMAGES|VIDEOS|{'.json','.csv'}:
                self.serve_file(path)
            else:
                self.send_error(403)
        else:
            self.send_error(404)

    def do_POST(self):
        origin = self.headers.get('Origin')
        host = self.headers.get('Host')
        if host not in {f'127.0.0.1:{PORT}', f'localhost:{PORT}'} or (origin and origin != 'http://' + str(host)):
            self.json_response({'error':'Yêu cầu không hợp lệ'},403)
            return
        try:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            thresholds = thresholds_from_query(query)
            if parsed.path == '/api/upload':
                name = query.get('name',['file.jpg'])[0]
                ext = Path(name).suffix.lower()
                size = int(self.headers.get('Content-Length',0))
                if ext not in IMAGES|VIDEOS:
                    raise ValueError('Chọn ảnh JPG/PNG/WEBP/BMP hoặc video MP4/AVI/MOV/MKV.')
                if not 0 < size <= 512*1024*1024:
                    raise ValueError('Mỗi tệp cần nhỏ hơn hoặc bằng 512 MB.')
                job_id = uuid.uuid4().hex
                folder = RUNTIME/job_id/'input'
                folder.mkdir(parents=True)
                target = folder/('source'+ext)
                with target.open('wb') as f:
                    remaining = size
                    while remaining:
                        chunk = self.rfile.read(min(remaining, 1024*1024))
                        if not chunk: raise ValueError('Tệp tải lên bị gián đoạn')
                        f.write(chunk)
                        remaining -= len(chunk)
                self.json_response(new_job(folder,thresholds,name,job_id),202)
            elif parsed.path == '/api/sample':
                kind = query.get('kind',['image'])[0]
                filename = 'clip_kiem_thu.avi' if kind == 'video' else 'mau_1.jpg'
                self.json_response(local_file_job(DEMO / 'input' / filename, thresholds), 202)
            elif parsed.path == '/api/gallery':
                path = gallery_image(query.get('file', [''])[0])
                if path:
                    self.json_response(local_file_job(path, thresholds), 202)
                else:
                    self.json_response({'error': 'Không tìm thấy ảnh đã chọn.'}, 404)
            elif parsed.path == '/api/folder':
                length = int(self.headers.get('Content-Length',0))
                if length > 16384: raise ValueError('Dữ liệu quá lớn')
                value = json.loads(self.rfile.read(length))
                folder = Path(value['path']).expanduser().resolve()
                if not folder.is_dir(): raise ValueError('Thư mục không tồn tại.')
                if folder.is_relative_to(RUNTIME.resolve()) or RUNTIME.resolve().is_relative_to(folder):
                    raise ValueError('Hãy chọn thư mục ảnh/video riêng, ngoài thư mục chạy của trang thử.')
                self.json_response(new_job(folder,thresholds),202)
            elif parsed.path.startswith('/api/stop/'):
                JOBS[parsed.path.rsplit('/',1)[-1]]['stop'].set()
                self.json_response({'ok':True})
            else:
                self.json_response({'error':'Không tìm thấy thao tác'},404)
        except (ValueError,KeyError,OSError) as exc:
            self.json_response({'error':str(exc)},400)

    def log_message(self, fmt, *args):
        if not self.path.startswith('/api/jobs/'):
            print(fmt % args, flush=True)


class LocalHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


if __name__ == '__main__':
    MODEL = Detector(WEIGHTS, confidence=DEFAULT_CONFIDENCE, imgsz=IMAGE_SIZE, device='cpu')
    with LocalHTTPServer(('127.0.0.1', PORT), Handler) as server:
        print(f'READY http://127.0.0.1:{PORT}', flush=True)
        if os.environ.get('HELMET_OPEN_BROWSER') == '1':
            threading.Timer(0.5, webbrowser.open, args=(f'http://127.0.0.1:{PORT}/',)).start()
        server.serve_forever()
