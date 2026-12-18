"""Render an explicitly configured resident H3 pilot from the archived role launcher."""
import hashlib
import json
import re
from pathlib import Path


def validate_star_plan(plan):
    if plan=={'schema_version':1,'prefill_attention_backend':'torch_native'}:return 'star-torch-native-prefill'
    for name in ('star-turing-capacity-v1','star-turing-quadro-attention-v2','star-b-uneven-ffn-v1','fiu-gt-a30-attention-v1'):
        if plan==json.loads(Path(__file__).with_name(name+'.json').read_bytes()):return name
    raise ValueError("Unknown STAR per-role placement variant")


def qualified_plan(receipt, receipt_path):
    name = receipt.get('h3_resident_plan')
    evidence = receipt.get('evidence', {}).get('h3_resident_plan')
    if name is None and evidence is None:
        return None
    if (receipt['engine']!='H3' or receipt['fleet'] not in ('A','STAR') or not name or not evidence
            or name != evidence['path'] or Path(name).is_absolute()):
        raise ValueError('Resident H3 plan must match the A/H3 qualification evidence')
    path = (receipt_path.parent / name).resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != evidence['sha256']:
        raise ValueError('Resident H3 plan differs from the qualified file')
    if receipt['fleet']=='STAR':validate_star_plan(json.loads(path.read_bytes()))
    return path


def role_seed_plan(plan, run_id):
    """Materialize the stock-control process seeds for this qualification or replay."""
    control = plan.get("server_seed_control")
    if control is None:
        return None
    roles = {"prefill-0", "prefill-1", "ffn-0", "ffn-1", "attn"}
    if (not isinstance(control, dict) or set(control) != {"source_attempt_id", "source_evidence_sha256", "role_seeds"}
            or not isinstance(control["source_attempt_id"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", control["source_attempt_id"])
            or not isinstance(control["source_evidence_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", control["source_evidence_sha256"])
            or not isinstance(control.get("role_seeds"), dict)
            or set(control["role_seeds"]) != roles
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in control["role_seeds"].values())):
        raise ValueError("Invalid A/H3 deployment seed control")
    return {"schema_version": 1, "run_id": run_id, **control}


def render(launcher, plan_file, nodes):
    plan = json.loads(Path(plan_file).read_bytes())
    allowed = {'schema_version','heterogeneous_ffn_tp','routed_ffn_channels_by_tp_rank', 'attention_tp', 'prefill_attention_backend', 'ffn_omit_unused_lm_head', 'server_seed_control', *[f'{role}_{key}' for role in ('prefill','ffn','attention')
                                                  for key in ('static_fraction','cache_tokens')]}
    if set(plan) - allowed or plan.get('schema_version') != 1:
        raise ValueError('Unknown A/H3 resident plan contents')
    seed_plan = role_seed_plan(plan, "validation")
    text = launcher.read_text()
    if seed_plan and text.count('common+=(--random-seed "$OPENR1_H3_SERVER_SEED")') != 1:
        raise ValueError("Resident deployment requires the qualified per-role seed launcher")

    def replace(needle, replacement):
        nonlocal text
        if text.count(needle) != 1:
            raise ValueError(f'Resident pilot launcher no longer matches {needle!r}')
        text = text.replace(needle, replacement)

    if 'heterogeneous_ffn_tp' in plan:
        variant=validate_star_plan(plan)
        if variant=='fiu-gt-a30-attention-v1' and [nodes[k]['gpu'].removeprefix('GPU_') for k in ('prefill-1','prefill-2','decode-1','decode-2')]!=['TeslaT4','TeslaT4','A30','A30']:
            raise ValueError('The FIU-GATECH plan requires two T4s and two A30s')
        if variant=='star-turing-quadro-attention-v2' and nodes['decode-2']['gpu'].removeprefix('GPU_')!='RTX6000':
            raise ValueError("The 6144-slot STAR attention variant requires the physically assigned Quadro")
        if variant=='star-b-uneven-ffn-v1' and [nodes[k]['gpu'].removeprefix('GPU_') for k in ('decode-1','decode-2')]!=['RTX6000','TeslaT4']:
            raise ValueError('The unequal routed experts require the B-bound Quadro/T4 FFN order')
        replace('        rank="${role##*-}"', '        export SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK=1\n        rank="${role##*-}"')
    if 'prefill_attention_backend' in plan:
        if plan['prefill_attention_backend'] != 'torch_native':
            raise ValueError('Expected the released torch_native GPU prefill backend')
        replace('common=(--model-path', 'role_attention_impl=triton\ncase "$role" in prefill|prefill-0|prefill-1) role_attention_impl=torch_native ;; esac\ncommon=(--model-path')
        replace('--attention-backend triton', '--attention-backend "$role_attention_impl"')

    replacements = {}
    for role, fraction, tokens in [('prefill','0.86',4096),('ffn','0.83',1792),('attention','0.90',6144)]:
        key = role + '_static_fraction'
        if key in plan:
            value = plan[key]
            if type(value) not in (float,int) or not 0 < value <= 1:
                raise ValueError(f'{key} must be a fraction in (0,1]')
            marker = f'@{key}@'
            replace('--mem-fraction-static ' + fraction, marker)
            replacements[marker] = '--mem-fraction-static ' + str(value)
        key = role + '_cache_tokens'
        if key in plan:
            value = plan[key]
            if type(value) != int or value <= 0:
                raise ValueError(f'{key} must be a positive token count')
            marker = f'@{key}@'
            replace('--max-total-tokens ' + str(tokens), marker)
            replacements[marker] = '--max-total-tokens ' + str(value)
    tp = plan.get('attention_tp', 1)
    if type(tp) != int or tp not in (1,2):
        raise ValueError('A/H3 resident attention uses one or two local T4s')
    if tp == 2:
        ffn, attn = nodes['decode-1'], nodes['decode-2']
        first, second = int(attn['gpu_index']), int(ffn['gpu_index'])
        if ffn['management_ip'] != attn['management_ip'] or min(first,second) < 0 or first == second:
            raise ValueError('Local attention TP2 requires two distinct GPUs in the same decode guest')
        # Keep TP0 attention on its original GPU, across the actual StepMesh link from FFN TP0.
        needle = 'if [[ "$role" == attn ]]; then'
        replace(needle, needle + f'\n            export CUDA_VISIBLE_DEVICES={first},{second}')
        replace('--afd-perspective attn ', '--tp 2 --afd-perspective attn ')
    omit_head = plan.get('ffn_omit_unused_lm_head', False)
    if type(omit_head) is not bool:
        raise ValueError('ffn_omit_unused_lm_head must be boolean')
    if omit_head:
        marker = '        rank="${role##*-}"'
        replace(marker, '        export HEXGEN_FFN_OMIT_UNUSED_HEAD=1\n' + marker)
    for marker, option in replacements.items():
        replace(marker, option)
    return text
