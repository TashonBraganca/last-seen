"""Single-camera owner protocol. A response is a review suggestion only."""
from datetime import datetime, timezone, timedelta
from http.client import HTTPConnection
import hashlib, hmac, json, math
from pathlib import Path

LIGHTS = ('day', 'dusk', 'night_colour', 'infrared')


def require(test, message):
    if not test:
        raise ValueError(message)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def frame_card(path):
    card = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    share=card.get('lookalike_share',0)
    require(number(share) and 0<=share<=1,'Invalid lookalike share')
    v = card['embedding']
    require(isinstance(v, list) and 64 <= len(v) <= 4096 and all(map(number, v)) and any(v),
            'Expected a nonzero 64 to 4096 dimensional embedding')
    bins = card['capture_hour_bins']
    require(bins and all(all(map(number, row)) and 0 <= a <= b <= 24 and p >= 0
                         for row in bins for a,b,p in [row])
            and math.isclose(sum(row[2] for row in bins), 1, abs_tol=1e-5), 'Invalid capture bins')
    probs = card['regime_probs']
    require(set(probs) <= set(LIGHTS) and all(number(p) and p >= 0 for p in probs.values())
            and math.isclose(sum(probs.values()), 1, abs_tol=1e-5), 'Invalid regime probabilities')
    for cue in card['cues']:
        require(isinstance(cue['name'], str) and isinstance(cue['value'], str)
                and set(cue['visible_in']) <= set(LIGHTS), 'Invalid cue')
    return card


def signature(packet, secret):
    raw = json.dumps({k:v for k,v in packet.items() if k != 'hmac'},
                     sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()


def packet(card, case, cam, now, light, offset, secret, auth):
    # One simulated owner per recorder. Times are absolute IST minutes.
    pad = 60 if offset is None and cam['clock_trust'] != 'synced' else 0
    end = now + (offset or 0)
    q = dict(case_id=case, auth_id=auth, owner_id=cam['cam_id'],
             expires_at=(datetime.now(timezone.utc)+timedelta(minutes=5)).isoformat(),
             windows=[dict(cam_id=cam['cam_id'], start_cam_clock=end-30-pad, end_cam_clock=end+pad)],
             embedding=card['embedding'], top_k=5,
             cues=[c for c in card['cues'] if light in c['visible_in']])
    q['hmac'] = signature(q, secret)
    return q


def query(q, port, secret, light):
    if port:
        conn = HTTPConnection('127.0.0.1', port, timeout=10)
        try:
            conn.request('POST', '/query', json.dumps(q), {'Content-Type':'application/json'})
            response = conn.getresponse()
            require(response.status == 200, f'Owner returned HTTP {response.status}')
            body = response.read(1_000_001)
            require(len(body) <= 1_000_000, 'Response too large')
            rows = json.loads(body)['candidates']
        finally:
            conn.close()
    else:
        require(hmac.compare_digest(signature(q,secret), q['hmac']), 'Bad signature')
        require(datetime.fromisoformat(q['expires_at']) > datetime.now(timezone.utc), 'Expired')
        w = q['windows'][0]
        rows = [dict(case_id=q['case_id'], owner_id=q['owner_id'], cam_id=w['cam_id'],
                     t_cam_clock=(w['start_cam_clock']+w['end_cam_clock'])//2,
                     regime=light, height_px=65, score=.83, lr=3,
                     in_conformal_list=True, thumb_path=None)]
    return validate(rows,q)


def validate(rows,q):
    w = q['windows'][0]
    require(isinstance(rows,list) and len(rows)<=q['top_k'], 'Invalid owner list')
    for c in rows:
        require(c['case_id']==q['case_id'] and c['owner_id']==q['owner_id']
                and c['cam_id']==w['cam_id'], 'Wrong case, owner or camera')
        require(number(c['t_cam_clock']) and w['start_cam_clock']<=c['t_cam_clock']<=w['end_cam_clock']
                and c['regime'] in LIGHTS and number(c['height_px']) and c['height_px']>0
                and number(c['score']) and number(c['lr']) and c['lr']>0
                and type(c['in_conformal_list']) is bool, 'Invalid candidate data')
        thumb=c.get('thumb_path')
        require(thumb is None or (isinstance(thumb,str) and Path(thumb).name==thumb
                and Path(thumb).suffix.lower() in ('.jpg','.jpeg','.png')), 'Use a thumbnail basename')
    allowed = ('case_id','owner_id','cam_id','t_cam_clock','regime','height_px',
               'score','lr','in_conformal_list','thumb_path')
    return [{k:row.get(k) for k in allowed} for row in rows]
