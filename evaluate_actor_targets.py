"""Generate matched validation summaries from immutable actor-target adapters."""
import argparse
import hashlib
import time
from pathlib import Path

from peft import PeftModel
from transformers import set_seed

from curate_actor_targets import ROOT, SOURCE, read, save
from evaluate_attribution_selection import generate_batch, tensor_hashes
from sft_lab.config import SMALL_MODEL
from sft_lab.runtime import clear_memory, device_name
from sft_lab.training import load_base

PRIOR = SOURCE.parent / 'attribution-selection-v1'


def inventory(conditions):
    candidates = []
    for condition in conditions:
        folder = ROOT / 'runs' / condition
        assert read(folder / 'result.json')['updates'] == 50
        model_id = read(folder / 'run-settings.json')['model']
        for step in range(5, 51, 5):
            path = folder / 'checkpoints' / f'checkpoint-{step}'
            candidates.append({'id': f'{condition}__s{step:02d}', 'condition': condition,
                               'step': step, 'path': str(path)})
            if model_id != SMALL_MODEL:
                candidates[-1]['model_id'] = model_id
    previous = read(PRIOR / 'validation-selection-frozen.json')['winners']['summary_only']
    old = next(c for c in read(PRIOR / 'checkpoints.json') if c['id'] == previous)
    candidates.append({'id': 'previous_best__s40', 'condition': 'previous_best',
                       'step': 40, 'path': old['path']})
    if 'curated-v6' in conditions:
        anchor = read(ROOT / 'validation-selection-v4.json')['rankings']['original-v4'][0]
        candidates.append({key: anchor[key] for key in ('id', 'condition', 'step', 'path', 'model_id')})
    for candidate in candidates:
        candidate['weights_sha256'] = hashlib.sha256(
            (Path(candidate['path']) / 'adapter_model.safetensors').read_bytes()).hexdigest()
    return candidates


def evaluate(stage, conditions, version='v1'):
    assert device_name() == 'mps'
    set_seed(42)
    candidates = inventory(conditions)
    inventory_path = ROOT / 'candidate-inventory.json'
    if inventory_path.exists():
        previous = {c['id']: c for c in read(inventory_path)}
        for candidate in candidates:
            assert candidate['id'] not in previous or previous[candidate['id']] == candidate
        previous.update({c['id']: c for c in candidates})
        save(inventory_path, list(previous.values()))
    else:
        save(inventory_path, candidates)
    if stage == 'screen':
        rows = read(PRIOR / 'screen-25.json')
    else:
        selected = read(ROOT / f'screen-selection-{version}.json')['finalists']
        candidates = [c for c in candidates if c['id'] in selected]
        assert len(candidates) == len(selected)
        rows = read(PRIOR / 'validation-100.json')
    for candidate in candidates:
        folder = ROOT / 'outputs' / stage / candidate['id']
        if (folder / 'outputs.json').exists():
            continue
        assert hashlib.sha256((Path(candidate['path']) / 'adapter_model.safetensors').read_bytes()).hexdigest() == candidate['weights_sha256']
        clear_memory()
        base, tokenizer = load_base(candidate.get('model_id', SMALL_MODEL))
        base.set_attn_implementation('eager')
        tokenizer.padding_side = 'left'
        model = PeftModel.from_pretrained(base, candidate['path'], is_trainable=False).eval()
        model.config.use_cache = True
        before = tensor_hashes(model)
        progress = folder / 'progress.json'
        outputs = read(progress)['outputs'] if progress.exists() else []
        if stage == 'validation' and not outputs:
            screened = read(ROOT / 'outputs/screen' / candidate['id'] / 'outputs.json')
            assert screened['attention_backend'] == 'eager'
            assert screened['all_model_tensors_unchanged_after_every_example']
            outputs = screened['outputs']
        assert [r['id'] for r in outputs] == [r['id'] for r in rows[:len(outputs)]]
        started = time.monotonic()
        for row in rows[len(outputs):]:
            generated = generate_batch(model, tokenizer, [row], 'summary_only')[0]
            after = tensor_hashes(model)
            changed = [name for name in before if before[name] != after[name]]
            assert not changed, f'Inference changed tensors: {changed}'
            outputs.append(generated)
            save(progress, {'candidate': candidate['id'], 'outputs': outputs})
            print(stage, candidate['id'], len(outputs), '/', len(rows), flush=True)
        save(folder / 'outputs.json', {
            'candidate': candidate['id'], 'checkpoint_sha256': candidate['weights_sha256'],
            'attention_backend': 'eager', 'batch_size': 1, 'summary_token_cap': 256,
            'all_model_tensors_unchanged_after_every_example': True,
            'elapsed_seconds_this_process': time.monotonic() - started, 'outputs': outputs,
        })
        del model, base
        clear_memory()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['screen', 'validation'])
    parser.add_argument('--conditions', nargs='+', default=['original', 'curated-v1'])
    parser.add_argument('--version', default='v1')
    args = parser.parse_args()
    evaluate(args.stage, args.conditions, args.version)
