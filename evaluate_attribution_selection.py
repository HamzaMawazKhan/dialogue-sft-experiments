"""Inference only: compare immutable saved adapters on frozen evaluation sets."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from peft import PeftModel
from transformers import StoppingCriteria, StoppingCriteriaList, set_seed
from run_grounding_experiment import chat_ids, SMALL_MODEL
from sft_lab.training import load_base
from sft_lab.runtime import clear_memory, device_name

ROOT=Path(__file__).resolve().parent/'results/full/speaker-grounding/attribution-selection-v1'

def read(path):return json.loads(path.read_text())
def tensor_hashes(model):
    """Inference must never alter checkpoint tensors, including on the GPU."""
    torch.mps.synchronize()
    return {k:hashlib.sha256(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            for k,v in model.state_dict().items()}
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def padded(sequences, pad_id, device):
    width=max(map(len,sequences))
    ids=torch.tensor([[pad_id]*(width-len(row))+row for row in sequences],device=device)
    mask=torch.tensor([[0]*(width-len(row))+[1]*len(row) for row in sequences],device=device)
    return ids,mask


class StopOnHeading(StoppingCriteria):
    def __init__(self,tokenizer,start):self.tokenizer,self.start=tokenizer,start
    def __call__(self,input_ids,scores,**kwargs):
        texts=self.tokenizer.batch_decode(input_ids[:,self.start:],skip_special_tokens=True)
        return torch.tensor(['Summary:' in text for text in texts],device=input_ids.device)


def generate_batch(model,tokenizer,rows,arm):
    prefixes=[chat_ids(tokenizer,arm,row) for row in rows]
    notes=['']*len(rows);failed=[False]*len(rows);note_caps=[False]*len(rows)
    prediction=['']*len(rows);summary_caps=[False]*len(rows)
    options=dict(do_sample=False,use_cache=True,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
    with torch.inference_mode():
        if arm=='speaker_grounded':
            ids,mask=padded(prefixes,tokenizer.pad_token_id,model.device)
            result=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=512,
                stopping_criteria=StoppingCriteriaList([StopOnHeading(tokenizer,ids.shape[1])]),**options)
            for i,tokens in enumerate(result[:,ids.shape[1]:]):
                notes[i]=tokenizer.decode(tokens,skip_special_tokens=True)
                failed[i]='Summary:' not in notes[i]
                # Count non-padding generated tokens; cap is reported even on a format failure.
                note_caps[i]=sum(int(t)!=tokenizer.pad_token_id for t in tokens)>=512
                if not failed[i]:
                    notes[i]=notes[i].split('Summary:',1)[0]+'Summary:\n'
                    prefixes[i]+=tokenizer.encode(notes[i],add_special_tokens=False)
        valid=[i for i in range(len(rows)) if not failed[i]]
        if valid:
            ids,mask=padded([prefixes[i] for i in valid],tokenizer.pad_token_id,model.device)
            result=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=256,**options)
            for index,tokens in zip(valid,result[:,ids.shape[1]:]):
                prediction[index]=tokenizer.decode(tokens,skip_special_tokens=True).strip()
                summary_caps[index]=(len(tokens)>=256 and not any(int(t)==tokenizer.eos_token_id for t in tokens))
    return [{**row,'prediction':prediction[i],'generated_grounding':notes[i],
             'format_failure':failed[i] or not prediction[i],
             'grounding_format_failure':arm=='speaker_grounded' and not all(x in notes[i] for x in ('Speaker map:','Facts:','Summary:')),
             'summary_cap':summary_caps[i],'grounding_cap':note_caps[i]} for i,row in enumerate(rows)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['screen','finalists','test','batch-check'])
    args=parser.parse_args()
    assert device_name()=='mps','Apple GPU access is required for this evaluation.'
    protocol=read(ROOT/'protocol.json')
    set_seed(protocol['seed'])
    inventory=read(ROOT/'checkpoints.json')
    if args.stage in ('screen','batch-check'):
        rows=read(ROOT/'screen-25.json')
        candidates=inventory
        if args.stage=='batch-check':candidates=[inventory[0],next(c for c in inventory if c['arm']!=inventory[0]['arm'])]
    elif args.stage=='finalists':
        rows=read(ROOT/'validation-100.json')
        allowed=read(ROOT/'screen-selection-frozen.json')['finalists']
        candidates=[c for c in inventory if c['id'] in allowed]
    else:
        selection=read(ROOT/'validation-selection-frozen.json')
        allowed=selection['test_candidates']
        candidates=[c for c in inventory if c['id'] in allowed]
        rows=read(ROOT/'fresh-test-100.json')
        assert (ROOT/'test-annotations-frozen.json').exists(),'Annotate test sources only after selection, before seeing test outputs.'
    # Training is deliberately absent: only checkpoint loading and greedy decoding.
    for candidate in candidates:
        folder=ROOT/'outputs'/args.stage/candidate['id']
        destination=folder/'outputs.json'
        if destination.exists():continue
        assert hashlib.sha256((Path(candidate['path'])/'adapter_model.safetensors').read_bytes()).hexdigest()==candidate['weights_sha256']
        clear_memory(); base,tokenizer=load_base(SMALL_MODEL)
        if args.stage=='test':
            # Frozen choices are unchanged. Apply the verified safe attention
            # implementation uniformly to all four final-test candidates.
            base.set_attn_implementation('eager')
        tokenizer.padding_side='left'
        model=PeftModel.from_pretrained(base,candidate['path'],is_trainable=False).eval()
        model.config.use_cache=True
        initial_tensor_hashes=tensor_hashes(model) if args.stage=='test' else None
        if args.stage=='batch-check':
            batch=generate_batch(model,tokenizer,rows[:4],candidate['arm'])
            single=[generate_batch(model,tokenizer,[row],candidate['arm'])[0] for row in rows[:4]]
            matches=[a['prediction']==b['prediction'] and a['generated_grounding']==b['generated_grounding'] for a,b in zip(batch,single)]
            save(destination,{'candidate':candidate['id'],'matches':matches,'batch':batch,'single':single})
            print('Batch check',candidate['arm'],matches,flush=True)
        else:
            progress=folder/'progress.json'
            outputs=read(progress)['outputs'] if progress.exists() else []
            if args.stage=='finalists' and not outputs:
                initial=read(ROOT/'outputs/screen'/candidate['id']/'outputs.json')['outputs']
                assert [r['id'] for r in rows[:25]]==[r['id'] for r in initial]
                outputs=initial
            started=time.monotonic()
            for start in range(len(outputs),len(rows),protocol['inference_batch_size']):
                generated=generate_batch(model,tokenizer,rows[start:start+protocol['inference_batch_size']],candidate['arm'])
                if args.stage=='test':
                    current=tensor_hashes(model)
                    changed=[k for k in initial_tensor_hashes if initial_tensor_hashes[k]!=current[k]]
                    assert not changed, f'Inference changed model tensors: {changed}'
                outputs.extend(generated)
                save(progress,{'candidate':candidate['id'],'completed':len(outputs),'outputs':outputs})
                print(args.stage,candidate['id'],len(outputs),'/',len(rows),flush=True)
            save(destination,{'candidate':candidate['id'],'input_ids':[r['id'] for r in rows],
                 'batch_size':protocol['inference_batch_size'],'elapsed_seconds_this_process':time.monotonic()-started,
                 'attention_backend':'eager' if args.stage=='test' else 'sdpa',
                 'all_model_tensors_unchanged_after_every_example':args.stage=='test',
                 'outputs':outputs})
        del model,base;clear_memory()

if __name__=='__main__':main()
