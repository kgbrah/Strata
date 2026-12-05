"""Run matched cold-prefix and resumed-turn probes against the local Atomic API."""
import argparse
import json
import os
import random
import time
import urllib.request
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument('port', type=int)
parser.add_argument('output', type=Path)
args = parser.parse_args()
model = os.environ['STRATA_BENCH_MODEL']
root = f'http://127.0.0.1:{args.port}'
headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['STRATA_BENCH_API_KEY']}

def api(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    return json.load(urllib.request.urlopen(urllib.request.Request(root + path, data=data, headers=headers), timeout=600))

def complete(messages, cap):
    start = time.monotonic()
    result = api('/v1/chat/completions', {'model': model, 'messages': messages,
                 'temperature': 0, 'reasoning_effort':'off', 'max_tokens':cap})
    wall = time.monotonic() - start
    msg = result['choices'][0]['message']['content']
    return msg, {'wall_s': round(wall,3), 'usage':result['usage'], 'timings':result.get('timings'), 'answer':msg}

complete([{'role':'user','content':'Reply with OK.'}],8)
with args.output.open('x') as out:
    for i, lines in enumerate([320,1500,320,1500,320,1500]):
        rng = random.Random(73000+i)
        msg = [f'Job {rng.randrange(10**9)}. Read this inventory.']
        code = f'LANTERN-{rng.randrange(10**7)}'
        for n in range(lines):
            if n == lines//3:
                msg.append(f'The record marked PRIMARY has verification code {code}.')
            msg.append(f'Row {n}: {rng.choice(["cedar","amber","blue","silver"])}; quantity {rng.randrange(5000)}; location {rng.randrange(60)}.')
        msg.append('Return only the verification code of the PRIMARY record.')
        messages = [{'role':'user','content':'\n'.join(msg)}]
        reply, row = complete(messages,96)
        row.update(trial=i, phase='cold', correct=code in reply, exact=reply.strip()==code)
        print(json.dumps(row), file=out, flush=True)
        messages += [{'role':'assistant','content':reply},{'role':'user','content':'Write a Python function to parse the inventory rows, then explain its error handling in detail with examples.'}]
        _, row = complete(messages,200)
        row.update(trial=i,phase='followup')
        print(json.dumps(row), file=out, flush=True)
        print(i,row['usage']['completion_tokens'],flush=True)
