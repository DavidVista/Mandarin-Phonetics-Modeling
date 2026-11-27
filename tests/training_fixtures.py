"""Synthetic completed training runs for pipeline and report tests."""
import copy
import json
from phonetics.research.artifacts import file_sha256
from phonetics.experiment import SELECTION_RULE

TRAINING_MODELS = ('syllable','components','acoustic','components-acoustic-lambda-1','components-acoustic-lambda-10')
TRAINING_SEEDS = (0,1,2,3,4)
METRICS_SOURCE_SHA256 = '10d41722970c5472cfe9c3f09346ae977d95dab520fc8d72a4f26d3e7f935fbc'
CHARACTER_METRICS_SOURCE_SHA256 = '39f5ec037ac66e59fd338ce5d4efe99abc71ed059294fca5e03a145ed0f9fd84'

def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')

def make_training_fixture(root, *, character=False, epochs_by_model=None):
    runs={}
    for model in TRAINING_MODELS:
        run=root/'runs'/model/'exact-run';artifacts={};results=[]
        def save(name,value):
            path=run/name;write_json(path,value);artifacts[name]=file_sha256(path)
        epoch_limit = (epochs_by_model or {}).get(model, 3)
        for seed in range(5):
            history=[]
            for epoch in range(1,epoch_limit+1):
                row={'epoch':epoch}
                for split in ('train','validation'):
                    base=([1.,.4,.4][epoch-1] if split=='validation' else [1.2,.6,.5][epoch-1])+.01*seed
                    values={'characters':200 if split=='validation' else 1000,'steps':2}
                    if character:
                        values['characters'] += seed
                    if model=='syllable':
                        values.update(syllable_ce=base,objective=base,syllable_accuracy=.4+.15*epoch+.001*seed)
                    if model=='components' or model.startswith('components-acoustic'):
                        count=5-epoch+seed
                        values.update(initials_ce=base*1.2,finals_ce=base,tones_ce=base*.8,component_ce=base,
                            objective=base,initials_accuracy=.5+.1*epoch,finals_accuracy=.6+.08*epoch,
                            tones_accuracy=.7+.06*epoch,joint_ift_accuracy=.4+.12*epoch,
                            invalid_if_count=count,invalid_if_rate=count/values['characters'])
                    if model=='acoustic' or model.startswith('components-acoustic'):
                        weight=10. if model.endswith('lambda-10') else 1.
                        values.update(cosine=base*.1,weighted_cosine=weight*base*.1)
                        values['objective']=values.get('component_ce',0.)+values['weighted_cosine']
                    row[split]=values
                history.append(row)
            best=history[1]
            test=copy.deepcopy(best['validation']);test['characters']=300
            if 'invalid_if_count' in test:test['invalid_if_rate']=test['invalid_if_count']/300
            summary={'seed':seed,'status':'complete','best_epoch':2,'best_validation_objective':best['validation']['objective'],
                     'best_validation_metrics':best['validation'],'test_metrics':test}
            if character:
                summary['seed_input_hashes'] = {'train': f'{seed + 1:064x}', 'validation': f'{seed + 6:064x}',
                                                'vocabulary': f'{seed + 11:064x}', 'test': 'a' * 64}
            save(f'seed-{seed}/history.json',{'epochs':history});save(f'seed-{seed}/summary.json',summary)
            results.append(summary)
        save('summary.json',{'status':'complete','seeds_completed':5,'seed_results':results})
        # These files deliberately do not exist. The loader must never open weights/events.
        artifacts.update({'seed-0/best.pt':'f'*64,'seed-0/events.jsonl':'e'*64})
        manifest={'schema_version':1,'run_type':'training_run','status':'complete','run_id':run.name,
            'model_id':model,'seeds':list(range(5)),'seed_status':{str(s):'complete' for s in range(5)},
            'selection':SELECTION_RULE,'code_sha256':{'metrics.py':METRICS_SOURCE_SHA256},'artifacts':artifacts,
            'experiment_id':'synthetic','experiment_hashes':{'manifest.json':'a'*64,'splits.json':'b'*64},
            'config':{'training':{'epochs':3},'training_seeds':list(range(5))},
            'lambda_cosine':10. if model.endswith('lambda-10') else 1. if model.endswith('lambda-1') else None}
        if character:
            if model == 'syllable':
                manifest['schema_version'] = 2
            manifest['config'] = {'schema_version': 4, 'training': {'epochs': 3}, 'seed_count': 5}
            manifest['code_sha256']['metrics.py'] = CHARACTER_METRICS_SOURCE_SHA256
        if epochs_by_model is not None:
            manifest['config']['training']['epochs_by_model'] = epochs_by_model
            manifest['epoch_limit'] = epoch_limit
        write_json(run/'manifest.json',manifest)
        runs[model]={'path':run,'manifest_sha256':file_sha256(run/'manifest.json')}
    return runs
