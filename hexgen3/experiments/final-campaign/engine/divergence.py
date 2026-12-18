"""Compare the first divergent full logit vectors on their shared token history."""
import argparse
import io
import json
from pathlib import Path
import tarfile

import torch


def tensors(archives):
    for path in archives:
        with tarfile.open(path) as stream:
            for member in stream:
                if member.isfile() and member.name.endswith('.pt'):
                    raw = io.BytesIO(stream.extractfile(member).read())
                    yield path.name + '/' + member.name, torch.load(raw, map_location='cpu', weights_only=True)


def compare(replies, expected, observed):
    references = {row['id']:(name,row) for name,row in expected if 'input_ids' in row and 'logits' in row}
    mismatches = []
    for row in replies:
        if 'output_ids' not in row:
            raise ValueError(f"Request {row['id']} has no completed token history")
        source, ref = references[row['id']]
        expected_ids = ref['logits'].argmax(-1).tolist()
        actual = row['output_ids']
        if len(expected_ids) != len(actual) or list(ref['input_ids']) != row['input_ids']:
            raise ValueError(f"Length or input mismatch for {row['id']}")
        divergence = next((i for i,(x,y) in enumerate(zip(expected_ids,actual)) if x != y), None)
        if divergence is not None:
            mismatches.append((row,source,ref,expected_ids,divergence))
    found = {}
    for name, payload in observed:
        if 'logits' not in payload:
            continue
        for client,refpath,ref,ids,step in mismatches:
            rid = client['request_id']
            if 'output_histories' in payload:
                if rid not in payload['request_ids']:
                    continue
                idx = payload['request_ids'].index(rid)
                if payload['input_ids'][idx] != client['input_ids'] or payload['output_histories'][idx] != ids[:step]:
                    continue
            elif 'context' in payload:
                if rid not in payload['context']['ids']:
                    continue
                idx = payload['context']['ids'].index(rid)
                offset = 0 if step == 0 else len(ref['input_ids']) + step - 1
                if payload['sequence_offset'] != offset:
                    continue
            else:
                continue
            x = ref['logits'][step].float()
            y = payload['logits'][idx].float()
            if x.shape != y.shape:
                raise ValueError('Reference and deployed vocab size differ')
            if y.argmax().item() != client['output_ids'][step]:
                continue
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise ValueError('Nonfinite logits in smoke diagnostic')
            candidates = sorted({*x.topk(5).indices.tolist(), *y.topk(5).indices.tolist()})
            record={'id':client['id'],'request_id':rid,'first_divergent_step':step,
                    'input_ids':client['input_ids'],'common_generated_prefix':ids[:step],
                    'reference_token':ids[step],'actual_token':client['output_ids'][step],
                    'source_reference':refpath,'source_actual':name,'max_abs_delta':(x-y).abs().max().item(),
                    'mean_abs_delta':(x-y).abs().mean().item(),
                    'top_union':[{'id':i,'reference_logit':x[i].item(),'actual_logit':y[i].item()} for i in candidates]}
            found.setdefault(rid,record)
    if set(found) != {row['request_id'] for row,*_ in mismatches}:
        raise ValueError('At least one first-divergent raw logit vector is missing')
    return list(found.values())


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replies',type=Path,required=True)
    p.add_argument('--reference',type=Path,nargs='+',required=True)
    p.add_argument('--actual',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows=[json.loads(line) for line in a.replies.read_text().splitlines()]
    result=compare(rows,tensors(a.reference),tensors(a.actual))
    with a.output.open('x') as out:
        json.dump({'schema_version':1,'compared_requests':len(rows),'divergences':result},out,indent=2)
        out.write('\n')
