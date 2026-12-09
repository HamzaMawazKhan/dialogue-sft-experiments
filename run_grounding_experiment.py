"""Controlled speaker-grounding experiment; no test-based model selection.

Run training and inference separately. Development loss covers summary tokens
only, conditional on each arm's native prefix (gold grounding for structured).
Consequently development losses select checkpoints within an arm, not rank arms.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from sft_lab.config import ORIGINAL_PROMPT, SMALL_MODEL, TARGET_MODULES
from sft_lab.evaluation import score_outputs
from sft_lab.runtime import clear_memory, device_name, environment
from sft_lab.storage import read_json, write_json
from sft_lab.training import load_base, PersistProgress, SaveBestValidation

ROOT = Path(__file__).resolve().parent / 'results/full/speaker-grounding/experiment-v1'
STRUCTURED_PROMPT = (
    'Summarize the following dialogue in one or two sentences. Before the summary, '
    'identify each speaker and list the key facts with their correct speaker. '
    'Use exactly these headings: Speaker map:, Facts:, Summary:. '
    'Do not invent names or facts.\n\n{dialogue}'
)
ARMS = ('summary_only', 'speaker_grounded')
SETTINGS = dict(model=SMALL_MODEL, seed=42, updates=50, eval_steps=5,
                learning_rate=2e-4, rank=16, alpha=32, dropout=.05,
                batch_size=1, accumulation_steps=16, max_length=2048,
                summary_generation_cap=256, grounding_generation_cap=512)


def prompt(arm, dialogue):
    template = ORIGINAL_PROMPT if arm == 'summary_only' else STRUCTURED_PROMPT
    return template.format(dialogue=dialogue)


def grounding(row, annotations):
    annotation = annotations[row['id']]
    mapping = '\n'.join(f'{speaker} = {description}' for speaker, description in annotation['speaker_map'].items())
    facts = '\n'.join('- ' + fact for fact in annotation['facts'])
    return f'Speaker map:\n{mapping}\nFacts:\n{facts}\nSummary:\n'


def chat_ids(tokenizer, arm, row):
    return tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt(arm, row['dialogue'])}],
        tokenize=True, add_generation_prompt=True)


def encoded_rows(tokenizer, rows, annotations, arm, development=False):
    examples, accounting = [], []
    for row in rows:
        prefix = chat_ids(tokenizer, arm, row)
        structure = [] if arm == 'summary_only' else tokenizer.encode(grounding(row, annotations), add_special_tokens=False)
        summary = tokenizer.encode(row['summary'], add_special_tokens=False) + [tokenizer.eos_token_id]
        ids = prefix + structure + summary
        assert len(ids) <= SETTINGS['max_length'], (row['id'], len(ids))
        labels = [-100] * len(prefix) + ([-100] * len(structure) if development else structure) + summary
        assert labels[-len(summary):] == summary
        examples.append({'input_ids': ids, 'attention_mask': [1]*len(ids), 'labels': labels})
        accounting.append({'id': row['id'], 'input_tokens': len(ids), 'grounding_tokens': len(structure), 'summary_tokens': len(summary)})
    return Dataset.from_list(examples), accounting


class PadBatch:
    """Right-pad model inputs and exclude padding from the loss."""
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        length = max(len(row['input_ids']) for row in rows)
        return {key: torch.tensor([row[key] + [fill]*(length-len(row[key])) for row in rows])
                for key, fill in [('input_ids', self.pad_id), ('attention_mask', 0), ('labels', -100)]}


def prepare():
    annotations = read_json(ROOT/'grounding-annotations.json')
    train = read_json(ROOT/'train-conversations.json')
    dev = read_json(ROOT/'development.json')
    assert len(annotations) == 220 and len(train) == 200
    # Source review found the original validation reference swaps buyer and seller.
    # Correct this in BOTH arms, retaining the frozen original for provenance.
    for row in dev:
        if row['id'] == 'dev_326':
            row['summary'] = '#Person2# asks #Person1# about the stereo warranty, the store return policy, and the manufacturer warranty. #Person1# explains them and #Person2# decides to buy the stereo.'
    write_json(ROOT/'development-reviewed.json', dev)
    write_json(ROOT/'development-corrections.json', {'dev_326': 'Original reference reversed buyer and salesperson. Corrected in both arms after source review, before training.'})
    tokenizer = AutoTokenizer.from_pretrained(SMALL_MODEL)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    datasets, counts = {}, {}
    for arm in ARMS:
        datasets[arm] = []
        counts[arm] = {}
        for split, rows in [('train', train), ('development', dev)]:
            dataset, accounting = encoded_rows(tokenizer, rows, annotations, arm, split == 'development')
            datasets[arm].append(dataset)
            counts[arm][split] = accounting
    # Every validation example supervises exactly the same summary tokens.
    for left, right in zip(datasets[ARMS[0]][1], datasets[ARMS[1]][1]):
        assert [x for x in left['labels'] if x != -100] == [x for x in right['labels'] if x != -100]
    write_json(ROOT/'token-accounting.json', counts)
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
              ['train-conversations.json', 'development-reviewed.json', 'grounding-annotations.json', 'fresh-test-100.json']}
    protocol = {'settings': SETTINGS, 'hashes': hashes, 'structured_prompt': STRUCTURED_PROMPT,
                'control_prompt': ORIGINAL_PROMPT, 'selection': 'Lowest native-format summary-only development loss among steps 5..50. Gold grounding precedes structured development summaries; losses are not directly comparable across arms.',
                'inference': 'Generate grounding without gold information, then a maximum of 256 summary tokens; 512-token grounding limit. Format failures reported separately.',
                'fairness': 'Same 200 conversations, same summary targets, same sample order and optimizer update budget. Structured arm has more supervised tokens and compute.'}
    path = ROOT/'protocol.json'
    if path.exists():
        assert read_json(path) == protocol, 'Protocol changed after freeze'
    else:
        write_json(path, protocol)
    print('Verified 200 matched targets, 20 development targets, 220 annotations, no truncation.', flush=True)
    return tokenizer, datasets


def train_arm(arm, tokenizer, datasets, *, folder=None, learning_rate=2e-4, rank=16):
    """Train one arm; optional settings support matched, validation-only sweeps."""
    folder = Path(folder) if folder is not None else ROOT/arm
    folder.mkdir(parents=True, exist_ok=True)
    run_settings = {**SETTINGS, 'learning_rate': learning_rate, 'rank': rank, 'alpha': 2*rank}
    config_path = folder/'run-settings.json'
    if config_path.exists():
        assert read_json(config_path) == run_settings, 'Existing run uses different hyperparameters'
    else:
        write_json(config_path, run_settings)
    if (folder/'result.json').exists():
        return
    clear_memory()
    set_seed(42)
    model, _ = load_base(SMALL_MODEL)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=.05,
                           bias='none', target_modules=TARGET_MODULES, task_type='CAUSAL_LM'))
    model.enable_input_require_grads()
    model.config.use_cache = False
    args = TrainingArguments(output_dir=str(folder/'checkpoints'), max_steps=50,
        per_device_train_batch_size=1, gradient_accumulation_steps=16,
        per_device_eval_batch_size=1, prediction_loss_only=True,
        learning_rate=learning_rate, lr_scheduler_type='cosine', warmup_steps=0,
        optim='adamw_torch', max_grad_norm=1., gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}, fp16=False, bf16=False,
        seed=42, data_seed=42, logging_steps=1, logging_nan_inf_filter=False,
        eval_strategy='steps', eval_steps=5, save_strategy='steps', save_steps=5,
        save_total_limit=10, report_to='none', dataloader_num_workers=0,
        dataloader_pin_memory=False, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=datasets[0], eval_dataset=datasets[1],
        data_collator=PadBatch(tokenizer.pad_token_id), processing_class=tokenizer,
        callbacks=[PersistProgress(folder/'progress.json'), SaveBestValidation(folder)])
    write_json(folder/'environment.json', environment())
    started = time.monotonic()
    initial = trainer.evaluate()['eval_loss']
    resume = get_last_checkpoint(str(folder/'checkpoints')) if (folder/'checkpoints').exists() else None
    trainer.train(resume_from_checkpoint=resume)
    assert trainer.state.global_step == 50
    trainer.save_model(str(folder/'final_adapter'))
    write_json(folder/'result.json', {'arm': arm, 'settings': run_settings, 'updates': 50, 'initial_validation_loss': initial,
               'best': read_json(folder/'best_validation.json'), 'logs': trainer.state.log_history,
               'elapsed_seconds': time.monotonic()-started})
    trainer.accelerator.free_memory()
    del trainer, model
    clear_memory()


class StopAtSummary(torch.nn.Module):
    """Stop after the generated Summary: heading, never after a prompt occurrence."""
    def __init__(self, tokenizer, start):
        super().__init__()
        self.tokenizer, self.start = tokenizer, start

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0, self.start:], skip_special_tokens=True)
        return 'Summary:' in text


def evaluate_arm(arm):
    from transformers import StoppingCriteriaList
    folder = ROOT/arm
    output_path = folder/'test-outputs.json'
    if output_path.exists():
        return
    set_seed(42)
    base, tokenizer = load_base(SMALL_MODEL)
    model = PeftModel.from_pretrained(base, str(folder/'best_adapter')).eval()
    model.config.use_cache = True
    rows = read_json(ROOT/'fresh-test-100.json')
    outputs = read_json(folder/'test-progress.json') if (folder/'test-progress.json').exists() else []
    for row in rows[len(outputs):]:
        ids = torch.tensor([chat_ids(tokenizer, arm, row)], device=device_name())
        prefix_text, format_error, prefix_cap = '', False, False
        with torch.inference_mode():
            if arm == 'speaker_grounded':
                generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                    max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    stopping_criteria=StoppingCriteriaList([StopAtSummary(tokenizer, ids.shape[1])]))
                prefix_text = tokenizer.decode(generated[0, ids.shape[1]:], skip_special_tokens=True)
                prefix_cap = generated.shape[1]-ids.shape[1] >= 512
                format_error = 'Summary:' not in prefix_text
                if not format_error:
                    # Re-encode only generated text through the heading, never gold facts.
                    prefix_text = prefix_text.split('Summary:', 1)[0]+'Summary:\n'
                    ids = torch.cat([ids, torch.tensor([tokenizer.encode(prefix_text, add_special_tokens=False)], device=device_name())], dim=1)
            if format_error:
                prediction, cap = '', False
            else:
                generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                    max_new_tokens=256, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id)
                new_ids = generated[0, ids.shape[1]:]
                prediction = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                cap = len(new_ids) >= 256 and int(new_ids[-1]) != tokenizer.eos_token_id
        outputs.append({'id': row['id'], 'source_index': row['source_index'], 'dialogue': row['dialogue'],
            'reference': row['summary'], 'prediction': prediction, 'generated_grounding': prefix_text,
            'format_error': format_error or not prediction, 'grounding_cap': prefix_cap, 'capped': cap})
        write_json(folder/'test-progress.json', outputs)
        print(arm, 'test', len(outputs), '/100', flush=True)
    write_json(output_path, score_outputs(outputs))
    del model, base
    clear_memory()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'train', 'evaluate'])
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare()
        return
    assert device_name() == 'mps', 'This local experiment requires the Apple GPU.'
    if args.stage == 'train':
        tokenizer, datasets = prepare()
        for arm in ARMS:
            train_arm(arm, tokenizer, datasets[arm])
    else:
        assert all((ROOT/arm/'result.json').exists() for arm in ARMS)
        for name, digest in read_json(ROOT/'protocol.json')['hashes'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
        selection = {arm: read_json(ROOT/arm/'best_validation.json') for arm in ARMS}
        write_json(ROOT/'selected-checkpoints-before-test.json', selection)
        for arm in ARMS:
            evaluate_arm(arm)

if __name__ == '__main__':
    main()
