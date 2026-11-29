"""Completed measurement and stage-specific recipe consistency checks."""
import copy
import json
from pathlib import Path
import yaml

ROOT=Path(__file__).parents[1]


def test_completed_results():
    result=json.loads((ROOT/'results/selected_results.json').read_text())
    assert result['pending']==[]
    staged=next(p for p in result['profiles'] if p['model']=='Qwen3.5-4B' and p['execution_track']=='joint_action')
    execution=staged['execution']
    assert (execution['all']['successes'],execution['all']['episodes'])==(132,209)
    assert [(execution[s]['successes'],execution[s]['episodes']) for s in ['test_iid','test_compositional','test_visual_ood']]==[(67,69),(39,70),(26,70)]
    assert sum(execution[s]['successes'] for s in ['test_iid','test_compositional','test_visual_ood'])==execution['all']['successes']
    detailed=json.loads((ROOT/'results/qwen35_4b_joint_action.json').read_text())
    assert detailed['checkpoint_sha256']==staged['execution_checkpoint_sha256']
    assert detailed['training']['action_global_batch']==512
    recipe=yaml.safe_load((ROOT/'configs/qwen35_4b_complete.yaml').read_text())
    assert recipe['training']['global_ee_batch']==256
    assert recipe['training']['joint_action']['action_global_ee_batch']==512


def test_stage_batch_routing(tmp_path,monkeypatch):
    from omnibench.settings import CONFIG
    from omnibench import orchestrator,runner_evaluation
    original=copy.deepcopy(CONFIG);commands=[]
    try:
        CONFIG['paths']['outputs']=str(tmp_path/'outputs')
        CONFIG['training']['joint_action']['action_global_ee_batch']=512
        monkeypatch.setattr(orchestrator.subprocess,'run',lambda *args,**kwargs:None)
        monkeypatch.setattr(orchestrator.subprocess,'call',lambda args,**kwargs:commands.append(args) or 0)
        monkeypatch.setattr(runner_evaluation,'report',lambda *args:None)
        orchestrator.run(CONFIG['model'],16,['joint_action'])
        training=[args for args in commands if '_train' in args]
        joint=next(args for args in training if args[args.index('--mode')+1]=='joint')
        action=next(args for args in training if args[args.index('--mode')+1]=='action')
        assert '--ee-global-batch-size' not in joint
        assert action[action.index('--ee-global-batch-size')+1]=='512'
    finally:
        CONFIG.clear();CONFIG.update(original)


def test_llama1b_completed_merge():
    result=json.loads((ROOT/'results/selected_results.json').read_text())
    assert {p['model'] for p in result['profiles']}=={'Qwen3.5-2B','Llama-3.2-3B-Instruct','Qwen3.5-4B','Llama-3.2-1B-Instruct'}
    detail=json.loads((ROOT/'results/llama32_1b_completed.json').read_text())
    assert set(detail['tracks'])=={'action','qa','joint_action'}
    recipe=yaml.safe_load((ROOT/'configs/llama32_1b_complete.yaml').read_text())
    assert recipe['models']['llama32_1b']['revision']==detail['model_revision']
    assert recipe['runtime']['devices']==16
    assert recipe['training']['joint_action']['action_global_ee_batch']==512
    expected={'action':(5800,[92,60,30,2]),'joint_action':(4800,[105,57,34,14])}
    for track,(step,successes) in expected.items():
        profile=next(p for p in result['profiles'] if p['model']==detail['model'] and p['execution_track']==track)
        record=detail['tracks'][track]
        assert profile['execution_checkpoint_sha256']==record['checkpoint_sha256']
        assert record['selected_phase_step']==step and record['execution_errors']==0
        assert [record['execution'][s]['successes'] for s in ['all','test_iid','test_compositional','test_visual_ood']]==successes
        assert sum(record['execution'][s]['successes'] for s in ['test_iid','test_compositional','test_visual_ood'])==successes[0]
        assert sum(record['execution'][s]['episodes'] for s in ['test_iid','test_compositional','test_visual_ood'])==209
        assert profile['execution']==record['execution']
    assert detail['tracks']['qa']['selected_phase_step']==1100
    assert detail['training_phases']['joint_representation']['completion']['best_step']==1100
    assert detail['training_phases']['action_specialization']['completion']['steps']==4900


def test_fetch_respects_pinned_revision(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import huggingface_hub
    from omnibench.settings import CONFIG
    from omnibench.cli import fetch
    original=copy.deepcopy(CONFIG);calls=[]
    recipe=yaml.safe_load((ROOT/'configs/llama32_1b_complete.yaml').read_text())
    revision=recipe['models']['llama32_1b']['revision']
    def info(repository,revision=None):
        calls.append(('metadata',repository,revision));return SimpleNamespace(sha=revision)
    def download(repository,**kwargs):calls.append(('snapshot',repository,kwargs['revision']))
    try:
        CONFIG['paths'].update(models=str(tmp_path/'models'),outputs=str(tmp_path/'outputs'))
        CONFIG['models']['llama32_1b']=recipe['models']['llama32_1b']
        monkeypatch.setattr(huggingface_hub,'HfApi',lambda:SimpleNamespace(model_info=info))
        monkeypatch.setattr(huggingface_hub,'snapshot_download',download)
        fetch('llama32_1b')
        assert calls==[('metadata','meta-llama/Llama-3.2-1B-Instruct',revision),('snapshot','meta-llama/Llama-3.2-1B-Instruct',revision)]
        receipt=json.loads((tmp_path/'outputs/asset_receipts/llama32_1b.json').read_text())
        assert receipt[0]['revision']==revision
    finally:
        CONFIG.clear();CONFIG.update(original)
