import hashlib
import json
import re
import runpy
import statistics
from pathlib import Path

root = Path(__file__).resolve().parents[3]
out = root / 'competition/artifacts/concise-reasoning/audit'
out.mkdir(parents=True, exist_ok=True)

def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]

def prompt(r):
    return r.get('prompt') or next(x['content'] for x in r['messages'] if x['role'] == 'user')

def classify(text):
    s = text.split('\n')[0].split('. ')
    m = re.match('(\\w+) has (\\d+) (.+)', s[0])
    if not m:
        return {'status': 'unrecognized'}
    who, q = m.group(1), int(m.group(2))
    other = None
    low = 0
    high = None
    failures = []
    for sentence in s[1:]:
        sentence = sentence.rstrip('.')
        m = re.fullmatch('(\\w+) has (\\d+) more than (\\d+) times as many .+ as (\\w+), and gives all of them to \\w+', sentence)
        if m:
            name, b, k, _ = m.groups()
            value = int(b) + int(k) * q
            if other is None:
                other = name
            if name != other:
                raise ValueError(sentence)
            if value < low or (high is not None and value > high):
                failures.append({'sentence': sentence, 'required': value, 'possible_other_min': low, 'possible_other_max': high})
            low = high = 0
            q += value
            continue
        m = re.fullmatch('(\\w+) gives (\\d+) .+ to (\\w+)', sentence)
        if m:
            a, n, b = m.groups()
            n = int(n)
            if a == who:
                q -= n
                other = other or b
                low += n
                high = None if high is None else high + n
            else:
                other = other or a
                if high is not None and high < n:
                    failures.append({'sentence': sentence, 'required': n, 'possible_other_max': high})
                low = max(0, low - n)
                high = None if high is None else high - n
                q += n
            continue
        m = re.fullmatch('(\\w+) gives (\\w+) (\\d+) .+', sentence)
        if m:
            a, b, n = m.groups()
            n = int(n)
            other = other or a
            if high is not None and high < n:
                failures.append({'sentence': sentence, 'required': n, 'possible_other_max': high})
            low = max(0, low - n)
            high = None if high is None else high - n
            q += n
            continue
        m = re.search('(?:then gets|delivery adds) (\\d+)', sentence, re.I)
        if m:
            q += int(m.group(1))
            continue
        m = re.search('(\\d+) .+ are lost', sentence)
        if m:
            q -= int(m.group(1))
            continue
        m = re.search('uses up (\\d+)', sentence)
        if m:
            q -= int(m.group(1))
            continue
        m = re.search('buys (\\d+) times as many', sentence)
        if m:
            q *= 1 + int(m.group(1))
            continue
        m = re.search('grows to (\\d+) times', sentence)
        if m:
            q *= int(m.group(1))
            continue
        m = re.search('sells (\\d+)%', sentence)
        if m:
            q = q * (100 - int(m.group(1))) // 100
            continue
        m = re.search('(?:into|among) (\\d+) (boxes|people)', sentence)
        if m:
            n = int(m.group(1))
            q //= n
            if m.group(2) == 'people' and high is not None:
                high += q
            continue
        if sentence.startswith('Each of the '):
            m = re.search('worth (\\d+) dollars', sentence)
            if m:
                q *= int(m.group(1))
            continue
        if sentence.startswith(('How many ', 'What are ')):
            continue
        raise ValueError(sentence)
    return {'status': 'contradiction' if failures else 'not_proven_contradictory', 'contradictions': failures, 'computed_answer': str(q)}
prior = root / 'competition/artifacts/concise-reasoning/prior'
training = {}
for name in ['train.jsonl', 'round1-distill.jsonl', 'round2-distill.jsonl']:
    rr = rows(prior / name)
    findings = []
    for r in rr:
        result = classify(prompt(r))
        findings.append({'id': r['id'], **result})
    training[name] = {'total': len(rr), 'contradictions': sum(x['status'] == 'contradiction' for x in findings), 'items': findings}
cloud = out
base = rows(cloud / 'base.jsonl')
candidate = rows(cloud / 'round2.jsonl')
checks = {}
for x in base:
    if x['suite'] == 'arithmetic_chains':
        checks[x['id']] = classify(x['prompt'])
if len(base) != 64 or [x['id'] for x in base] != [x['id'] for x in candidate]:
    raise ValueError('bad pairing')
summary = {}
for suite in ['arithmetic_chains', 'gsm8k_test', 'operational_transfer']:
    pairs = [(x, y) for x, y in zip(base, candidate, strict=False) if x['suite'] == suite and (suite != 'arithmetic_chains' or not checks[x['id']]['contradictions'])]

    def score(x):
        if x['id'] == 'gsm8k-test-1309':
            boxes = re.findall('\\\\boxed\\{([^{}]*)\\}', x['text'])
            return x['finished'] and x['num_tokens'] <= 3072 and bool(boxes) and (boxes[-1].strip().replace(',', '') == '2180')
        return x['finished'] and x['correct'] and (x['num_tokens'] <= 3072)
    summary[suite] = {'n': len(pairs), 'base_correct': sum((score(x) for x, y in pairs)), 'candidate_correct': sum((score(y) for x, y in pairs)), 'base_mean_tokens': statistics.mean((x['num_tokens'] for x, y in pairs)), 'candidate_mean_tokens': statistics.mean((y['num_tokens'] for x, y in pairs)), 'caveat': 'Selected after inspecting questions and outputs; descriptive only. No contradiction detected does not certify a question.'}
report = {'training': training, 'evaluation_chains': checks, 'rescore_3072': summary, 'key_correction': {'id': 'gsm8k-test-1309', 'original': '2280', 'corrected': '2180', 'calculation': '430 + (430 + 320) + 300 + (300 + 400)'}, 'limitations': ['Contradiction detection bounds the second person’s holdings; a passing row is not guaranteed valid.', 'Training sets can share IDs; counts are per file.', 'Rescoring is a post-hoc subset and not an independent evaluation.']}
(out / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
generator = runpy.run_path(str(root / 'scripts/before_training/generate_arithmetic_chains.py'))
fresh = generator['build_rows']('validation-clean-v1', 20261204, 64, 4, 10)
for row in fresh:
    q = None
    for i, sentence in enumerate(row['prompt'].split('\n')[0].split('. ')):
        sentence = sentence.rstrip('.')
        if i == 0:
            q = int(re.match('\\w+ has (\\d+)', sentence).group(1))
            continue
        m = re.search('(?:then gets|delivery adds|receives) (\\d+)', sentence, re.I)
        if m:
            q += int(m.group(1))
            continue
        m = re.search('(?:gives away|uses up) (\\d+)', sentence)
        if m:
            q -= int(m.group(1))
            continue
        m = re.search('(\\d+) .+ are lost', sentence)
        if m:
            q -= int(m.group(1))
            continue
        m = re.search('buys (\\d+) times', sentence)
        if m:
            q *= int(m.group(1)) + 1
            continue
        m = re.search('grows to (\\d+) times', sentence)
        if m:
            q *= int(m.group(1))
            continue
        m = re.search('sells (\\d+)%', sentence)
        if m:
            assert q * int(m.group(1)) % 100 == 0
            q -= q * int(m.group(1)) // 100
            continue
        m = re.search('(?:into|among) (\\d+) (?:boxes|people)', sentence)
        if m:
            assert q % int(m.group(1)) == 0
            q //= int(m.group(1))
            continue
        m = re.search('delivery gives \\w+ (\\d+) more than (\\d+) times', sentence)
        if m:
            q += int(m.group(1)) + int(m.group(2)) * q
            continue
        if sentence.startswith('Each of the '):
            q *= int(re.search('worth (\\d+) dollars', sentence).group(1))
            continue
        if sentence.startswith(('How many ', 'What are ')):
            continue
        raise ValueError(sentence)
    if str(q) != row['answer']:
        raise ValueError((row['id'], q, row['answer']))
    row['suite'] = 'arithmetic_chains_clean'
train = rows(prior / 'train.jsonl')
def norm(s):
    return ' '.join(re.findall('\\w+', s.casefold()))
seen = {norm(prompt(x)) for x in train}
matches = [r['id'] for r in fresh if norm(r['prompt']) in seen]
if matches:
    raise ValueError(matches)
payload = ''.join(json.dumps(x, sort_keys=True, ensure_ascii=False) + '\n' for x in fresh)
(out / 'clean-items.jsonl').write_text(payload)
meta = {'version': 1, 'split': 'validation-clean-v1', 'seed': 20261204, 'items': len(fresh), 'sha256': hashlib.sha256(payload.encode()).hexdigest(), 'generator_sha256': hashlib.sha256((root / 'scripts/before_training/generate_arithmetic_chains.py').read_bytes()).hexdigest(), 'checks': 'Independent rendered-sentence arithmetic parser; exact and normalized prompt check against 120 source rows.', 'limitations': ['Same template families as training, so template-level near-duplicates remain.', 'No semantic near-duplicate screening or human independent review.', 'Not yet evaluated by either model.']}
(out / 'clean-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
print(json.dumps({'training': {k: {'total': v['total'], 'contradictions': v['contradictions']} for k, v in training.items()}, 'eval_contradictions': sum(bool(x['contradictions']) for x in checks.values()), 'rescore': summary, 'fresh': meta}, indent=2))
