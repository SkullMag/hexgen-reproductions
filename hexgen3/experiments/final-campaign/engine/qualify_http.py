"""Run a finite, identified smoke or pilot batch against an already started deployment."""
import argparse
import asyncio
import io
import json
from pathlib import Path
import time

import aiohttp
from hexgen2.comparison_client import generate_request, validate_completion


async def run(args):
    cases = [json.loads(line) for line in args.trace.read_text().splitlines() if line.strip()]
    expected = json.loads(args.expected.read_text()) if args.expected else None
    if not cases or len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Expected a nonempty trace with unique request IDs')
    if expected is not None and set(expected) != {c['id'] for c in cases}:
        raise ValueError('Reference request set differs from smoke trace')
    cap = asyncio.Semaphore(args.inflight)
    rows = []
    pending = {}
    def report(event, **info):
        if args.progress:
            print(json.dumps({'schema_version': 1, 'attempt_id': args.attempt_id, 'event': event,
                              'utc_ns': time.time_ns(), 'monotonic_ns': time.monotonic_ns(), **info}), flush=True)
    async def heartbeat():
        while True:
            await asyncio.sleep(15)
            now = time.monotonic_ns()
            report('client_pending', pending_elapsed_s={rid:(now-start)/1e9 for rid,start in pending.items()})
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=args.timeout_s),
                                     trust_env=False) as session:
        async def one(index, case):
            async with cap:
                wire_id = f'{args.attempt_id}-{index}'
                record = {'schema_version': 1, 'attempt_id': args.attempt_id, 'request_id': wire_id,
                          'id': case['id'], 'input_ids': case['input_ids'], 'max_new_tokens': case['max_new_tokens'],
                          'start_monotonic_ns': time.monotonic_ns(), 'utc_ns': time.time_ns()}
                pending[wire_id] = record['start_monotonic_ns']
                report('client_submit', request_id=wire_id, timeout_s=args.timeout_s)
                chunks = io.StringIO() if args.require_streaming else None
                try:
                    payload = generate_request(args.request_format, wire_id, case['input_ids'], case['max_new_tokens'])
                    if args.require_streaming:
                        payload['stream'] = True
                        record.update(stream_requested=True, first_token_offset_s=None, first_body_byte_offset_s=None,
                                      first_chunk_token_count=None, generated_token_ids=[], last_stream_token_offset_s=None)
                    async with session.post(args.endpoint + '/generate', json=payload) as response:
                        record['http_status'] = response.status
                        if args.require_streaming:
                            from replay import read_response
                            if response.content_type != 'text/event-stream':
                                raise ValueError(f'Expected text/event-stream, received {response.content_type}')
                            record['response_content_type'] = response.content_type
                            def elapsed():
                                return (time.monotonic_ns() - record['start_monotonic_ns']) / 1e9
                            record['headers_offset_s'] = elapsed()
                            record['identity'] = {'attempt_id':args.attempt_id, 'request_id':wire_id}
                            record['response'] = await read_response(response, record, elapsed, chunks)
                        else:
                            record['response'] = await response.json()
                        validate_completion(args.request_format, response.status, record['response'],
                                            len(case['input_ids']), case['max_new_tokens'])
                    outputs = record['response'].get('token_ids', record['response'].get('output_ids'))
                    record['output_ids'] = outputs
                    record['passed'] = expected is None or outputs == expected[case['id']]
                    if not record['passed']:
                        reference = expected[case['id']]
                        step = next(i for i,(x,y) in enumerate(zip(reference, outputs)) if x != y)
                        record['first_divergence'] = {'step': step, 'common_output_history': reference[:step],
                                                       'expected': reference[step], 'observed': outputs[step]}
                except Exception as exc:
                    record.update(passed=False, error=repr(exc))
                if chunks is not None:
                    record.pop('identity', None)
                    record['stream_events'] = [json.loads(line) for line in chunks.getvalue().splitlines()]
                record['end_monotonic_ns'] = time.monotonic_ns()
                del pending[wire_id]
                report('client_terminal', request_id=wire_id, passed=record['passed'], error=record.get('error'),
                       output_tokens=len(record['output_ids']) if 'output_ids' in record else None)
                rows.append(record)
                with args.output.open('a') as out:
                    out.write(json.dumps(record, separators=(',', ':')) + '\n')
        observer = asyncio.create_task(heartbeat()) if args.progress else None
        try:
            await asyncio.gather(*(one(i, c) for i, c in enumerate(cases)))
        finally:
            if observer:
                observer.cancel()
                await asyncio.gather(observer, return_exceptions=True)
    if len(rows) != len(cases) or not all(r['passed'] for r in rows):
        raise SystemExit(2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--expected', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--attempt-id', required=True)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--request-format', choices=['hexgen2','sglang'], default='hexgen2')
    parser.add_argument('--inflight', type=int, default=3)
    parser.add_argument('--require-streaming',action='store_true')
    parser.add_argument('--progress', action='store_true')
    parser.add_argument('--timeout-s', type=int, default=300)
    args = parser.parse_args()
    if args.require_streaming and args.request_format != 'sglang':
        parser.error('Streaming qualification requires the SGLang interface')
    if args.inflight <= 0 or args.timeout_s <= 0:
        parser.error('Positive concurrency and timeout required')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch(exist_ok=False)
    asyncio.run(run(args))
