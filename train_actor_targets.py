"""Matched direct-summary training with immutable targets and eager attention.

Training loss is diagnostic. Checkpoints are selected later using generated
validation summaries, never the final test set. Each run starts from the base.
"""
import argparse
import hashlib
import time

from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from curate_actor_targets import ROOT, SOURCE, read, save
from run_grounding_experiment import encoded_rows, PadBatch, SETTINGS
from sft_lab.config import SMALL_MODEL, LARGE_MODEL, TARGET_MODULES
from sft_lab.runtime import clear_memory, device_name, environment
from sft_lab.training import load_base, PersistProgress


def train(condition):
    assert device_name() == 'mps', 'Apple GPU required.'
    path = SOURCE / 'train-conversations.json' if condition == 'original' else ROOT / f'{condition}-train.json'
    development_path = SOURCE / 'development-reviewed.json'
    folder = ROOT / 'runs' / condition
    settings = {
        **SETTINGS, 'condition': condition, 'attention_backend': 'eager',
        'train_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'development_sha256': hashlib.sha256(development_path.read_bytes()).hexdigest(),
        'selection': 'Generated-summary attribution-error-free coverage on validation; loss diagnostic only.',
    }
    paired_views = condition in ('curated-v2', 'curated-v3', 'original-v4', 'curated-v4', 'curated-v5', 'original-v6', 'curated-v6')
    if paired_views:
        version = condition.rsplit('-', 1)[1]
        settings['data_intervention'] = '200 sources, 400 paired speaker-label views, concise canonical targets'
        settings['data_protocol_sha256'] = hashlib.sha256((ROOT / f'protocol-{version}.json').read_bytes()).hexdigest()
        if version == 'v3':
            settings['learning_rate'] = 5e-5
            settings['data_intervention'] += '; first20 targets enriched with source-checked details'
        elif version == 'v4':
            settings['model'] = LARGE_MODEL
            settings['learning_rate'] = 5e-5
            settings['data_intervention'] = ('200 sources, 400 paired speaker-label views; ' +
                ('original targets' if condition == 'original-v4' else 'canonical targets; first40 enriched'))
        elif version == 'v5':
            settings['model'] = LARGE_MODEL
            settings['learning_rate'] = 5e-5
            settings['data_intervention'] = '200 source-reviewed fuller targets; 400 paired speaker-label views'
        elif version == 'v6':
            settings['model'] = LARGE_MODEL
            settings['learning_rate'] = 2e-5
            settings['data_intervention'] = ('200 sources,800 matched views; ' +
                ('duplicated original targets' if condition == 'original-v6' else 'equal mixture of source-checked concise and fuller targets'))
    config = folder / 'run-settings.json'
    if config.exists():
        assert read(config) == settings, 'Resume settings or data changed.'
    else:
        save(config, settings)
    if (folder / 'result.json').exists():
        print('Already complete:', condition, flush=True)
        return
    clear_memory()
    set_seed(42)
    base, tokenizer = load_base(settings['model'])
    base.set_attn_implementation('eager')
    train_rows, dev_rows = read(path), read(development_path)
    original = read(SOURCE / 'train-conversations.json')
    if condition in ('original-v6', 'curated-v6'):
        from prepare_actor_round_six import build_rows
        assert train_rows == build_rows(condition), 'Frozen v6 target/view provenance changed.'
    elif paired_views:
        from curate_concise_targets import swap_speakers
        reviews = read(ROOT / f'target-reviews-{version}.json')
        assert len(train_rows) == 400 and len(original) == len(reviews) == 200
        for source, direct, swapped in zip(original, train_rows[::2], train_rows[1::2]):
            assert direct['id'] == direct['source_id'] == swapped['source_id'] == source['id']
            assert direct['dialogue'] == source['dialogue']
            expected_target = source['summary'] if condition == 'original-v4' else reviews[source['id']]['summary']
            assert direct['summary'] == expected_target
            assert swapped['id'] == source['id'] + '__swapped'
            assert swapped['dialogue'] == swap_speakers(source['dialogue'])
            assert swapped['summary'] == swap_speakers(direct['summary'])
    else:
        assert [(r['id'], r['dialogue']) for r in train_rows] == [(r['id'], r['dialogue']) for r in original]
    train_data, train_counts = encoded_rows(tokenizer, train_rows, {}, 'summary_only')
    dev_data, dev_counts = encoded_rows(tokenizer, dev_rows, {}, 'summary_only', development=True)
    save(folder / 'token-accounting.json', {'train': train_counts, 'development': dev_counts})
    model = get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=.05, bias='none',
        target_modules=TARGET_MODULES, task_type='CAUSAL_LM'))
    model.enable_input_require_grads()
    model.config.use_cache = False
    args = TrainingArguments(
        output_dir=str(folder / 'checkpoints'), max_steps=50,
        per_device_train_batch_size=1, gradient_accumulation_steps=16,
        per_device_eval_batch_size=1, prediction_loss_only=True,
        learning_rate=settings['learning_rate'], lr_scheduler_type='cosine', warmup_steps=0,
        optim='adamw_torch', max_grad_norm=1., gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}, fp16=False, bf16=False,
        seed=42, data_seed=42, logging_steps=1, logging_nan_inf_filter=False,
        eval_strategy='steps', eval_steps=5, save_strategy='steps', save_steps=5,
        save_total_limit=10, report_to='none', dataloader_num_workers=0,
        dataloader_pin_memory=False, disable_tqdm=True)
    trainer = Trainer(
        model=model, args=args, train_dataset=train_data, eval_dataset=dev_data,
        data_collator=PadBatch(tokenizer.pad_token_id), processing_class=tokenizer,
        callbacks=[PersistProgress(folder / 'progress.json')])
    save(folder / 'environment.json', environment())
    started = time.monotonic()
    initial_loss = trainer.evaluate()['eval_loss']
    checkpoints = folder / 'checkpoints'
    resume = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
    trainer.train(resume_from_checkpoint=resume)
    assert trainer.state.global_step == 50
    trainer.save_model(str(folder / 'final_adapter'))
    save(folder / 'result.json', {
        'condition': condition, 'settings': settings, 'updates': 50,
        'initial_validation_loss': initial_loss, 'logs': trainer.state.log_history,
        'elapsed_seconds': time.monotonic() - started,
    })
    trainer.accelerator.free_memory()
    del trainer, model, base
    clear_memory()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('condition')
    train(parser.parse_args().condition)
