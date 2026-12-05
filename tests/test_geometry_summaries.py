"""Numerical and export contracts for geometry summary products."""
import itertools
import json
import shutil
from pathlib import Path
import tempfile
import unittest

import numpy as np

from phonetics.research.geometry_summaries import (
    AXES, CONTROL, aggregate, agreement_records, matched_acoustic, property_records, radar_groups, acoustic_control_source,
)
from phonetics.evaluation.reference_geometry import evaluate_geometry
from phonetics.encoder_jobs import validate_run_inventory
from phonetics.visualization.geometry_summaries import render_radar, render_properties
from phonetics.visualization.geometry_style import system_color


class SummaryTests(unittest.TestCase):
    def test_acoustic_cosine_preserves_permutation_ties_at_float64_precision(self):
        from phonetics.research.reference_geometry import _cosine_distances
        rng = np.random.default_rng(8)
        a = np.ones(768, dtype=np.float32)
        b = rng.normal(size=768).astype(np.float32)
        c = b[::-1].copy()
        labels = ['ba1','ma1','ba2']
        matrix = _cosine_distances(labels,dict(zip(labels,[a,b,c])))
        self.assertEqual(matrix.dtype,np.float64)
        self.assertLess(abs(matrix[0,1]-matrix[0,2]),1e-12)
        reference = np.array([[0,1,2],[1,0,3],[2,3,0]],dtype=float)
        rows = matched_acoustic(labels,[('a','x','1'),('b','x','1'),('a','y','1')],
                                reference,matrix,[True]*3,1e-12)
        trade = next(r for r in rows if r['metric']=='Trade-off')
        self.assertEqual((trade['value'],trade['model_ties'],trade['comparisons']),(.5,1,1))

    def test_acoustic_control_authenticates_experiment_supervision_bytes(self):
        from phonetics.artifacts import sha256_file,write_json,write_jsonl
        from phonetics.bundles import seal_bundle
        from phonetics.evaluation.acoustic_reference import EXTRACTION
        model={'id':'jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn',**EXTRACTION}
        def source(root,settings):
            root.mkdir()
            write_json(root/'labels.json',['ba1','ma1'])
            np.save(root/'targets.npy',np.array([[1,2],[2,1]],dtype=np.float32))
            write_jsonl(root/'inventory.jsonl',[{'label':s,'sha256':'b'*64} for s in ['ba1','ma1']])
            write_json(root/'inference.json',{'fixture':True})
            seal_bundle(root,'acoustic_targets',{'model':settings})
            return sha256_file(root/'manifest.json')
        def experiment(root,src,pin):
            root.mkdir()
            for name in ('labels.json','targets.npy'):
                shutil.copyfile(src/name,root/name)
            artifacts={n:sha256_file(root/n) for n in ('labels.json','targets.npy')}
            prepared=root/'prepared'
            prepared.mkdir()
            write_json(prepared/'fixture.json',{})
            seal_bundle(prepared,'character_prepared',{'acoustic_manifest_sha256':pin})
            manifest=json.loads((prepared/'manifest.json').read_text())
            manifest['artifacts'].update(artifacts)
            write_json(root/'prepared_manifest.json',manifest)
            return {'identity':{'prepared_manifest_sha256':sha256_file(root/'prepared_manifest.json')},'artifacts':artifacts}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);src=root/'zh-cn';pin=source(src,model)
            exp=root/'experiment';manifest=experiment(exp,src,pin)
            matrix,provenance=acoustic_control_source(exp,manifest,src,pin,['ba1','ma1'])
            self.assertEqual(provenance['acoustic_manifest_sha256'],pin)
            self.assertEqual(matrix.dtype,np.float64)
            from phonetics.research.reference_geometry import _cosine_distances
            expected = _cosine_distances(['ba1','ma1'], dict(zip(['ba1','ma1'],
                np.array([[1,2],[2,1]],dtype=np.float64))))
            np.testing.assert_array_equal(matrix, expected)
            shutil.rmtree(src)
            standalone, _ = acoustic_control_source(exp,manifest,None,None,['ba1','ma1'])
            np.testing.assert_array_equal(matrix, standalone)
            for name,settings in [('base',{**model,'id':'facebook/wav2vec2-base'}),
                                  ('wrong-layer',{**model,'layer':-2})]:
                other=root/name;other_pin=source(other,settings)
                other_exp=root/(name+'-experiment');other_manifest=experiment(other_exp,other,other_pin)
                other_matrix, _ = acoustic_control_source(other_exp,other_manifest,None,None,['ba1','ma1'])
                np.testing.assert_array_equal(matrix, other_matrix)
            unproven=root/'unproven';unproven_pin=source(unproven,None)
            unproven_exp=root/'unproven-experiment';unproven_manifest=experiment(unproven_exp,unproven,unproven_pin)
            unproven_matrix, _ = acoustic_control_source(unproven_exp,unproven_manifest,None,None,['ba1','ma1'])
            np.testing.assert_array_equal(matrix, unproven_matrix)
            np.save(exp/'targets.npy',np.array([[1,3],[2,1]],dtype=np.float32))
            manifest['artifacts']['targets.npy']=sha256_file(exp/'targets.npy')
            with self.assertRaisesRegex(ValueError,'supervision bytes'):
                acoustic_control_source(exp,manifest,src,pin,['ba1','ma1'])

    def test_acoustic_matches_contextual_availability(self):
        components = list(itertools.product('ab', 'xy', '12'))
        n = len(components)
        rng = np.random.default_rng(23)
        a = rng.uniform(.1, 2, size=(n,n))
        a = (a+a.T)/2
        np.fill_diagonal(a, 0)
        b = a.copy()
        np.fill_diagonal(b, .2)
        b[0,0] = np.nan
        tables,_ = evaluate_geometry(list(map(str,range(n))), components, np.stack([a,b]),
            systems=['DIMSIM','components'],contextual=True,tolerance=1e-12)
        control = matched_acoustic(list(map(str,range(n))),components,a,a,[False]+[True]*(n-1),1e-12)
        encoder = [r for r in agreement_records(tables) if r['system']=='components']
        self.assertEqual([r['comparisons'] for r in control],[r['comparisons'] for r in encoder])
        for row in control:
            if row['value'] is not None:
                self.assertAlmostEqual(row['value'],1)

    def test_mean_metrics_sample_sd_and_fixed_views(self):
        rows=[dict(system=s,metric='m',seed=i,value=v,comparisons=7)
              for s in ('trained','fixed') for i,v in enumerate((.5, .9))]
        result=aggregate(rows,['trained','fixed'],['m'],[0,1],fixed=['fixed'])
        self.assertAlmostEqual(result[0]['mean'],.7)
        self.assertAlmostEqual(result[0]['sd'],np.std([.5,.9],ddof=1))
        self.assertIsNone(result[1]['sd'])
        self.assertEqual(result[1]['training_seeds'],0)
        self.assertEqual(result[0]['support'][0]['comparisons'],7)
        with self.assertRaisesRegex(ValueError,'Missing'):
            aggregate(rows[:-1],['fixed'],['m'],[0,1])

    def test_equal_reading_weight_and_matched_polyphony(self):
        full=[dict(seed=0,system='components',pinyin=p,estimator='different_characters',
                   wins=w,ties=0,candidates=c) for p,w,c in [('a',1,1),('b',0,9)]]
        poly=[dict(seed=0,system='components',slice='main',population='main',score=.8,characters=3,pairs=4)]
        rows=property_records(full,poly,{'a','b'},['components'],[0])
        self.assertEqual(rows[0]['value'],.5)
        self.assertEqual(rows[0]['readings'],2)
        self.assertEqual(rows[1]['value'],.8)

    def test_dynamic_bert_and_atomic_bilstm_groups(self):
        models=['syllable-acoustic-lambda-3','components','pretrained-bert']
        groups,skipped=radar_groups('BERT',models)
        self.assertEqual(groups[0][1],[models+[CONTROL]])
        self.assertFalse(skipped)
        groups,skipped=radar_groups('BiLSTM',['components','components-acoustic-lambda-1',
            'components-acoustic-lambda-3','components-acoustic-lambda-10'])
        self.assertEqual([g[0] for g in groups],['bilstm-lambda-dimsim-agreement-radar'])
        self.assertEqual(len(skipped),2)
        self.assertNotEqual(system_color('components-acoustic-lambda-2'),system_color('components-acoustic-lambda-4'))
        experiment={'identity':{'config':{'model_ids':['components','syllable']}}}
        self.assertEqual(validate_run_inventory({'experiment':'x','evaluation':'y','syllable':'z','components':'a'},experiment),['syllable','components'])

    def test_missing_configured_bert_result_fails_before_export(self):
        from phonetics.research.geometry_summaries import publish_encoder
        control=[dict(seed=None,system=CONTROL,metric=m,value=.7,comparisons=4) for m in AXES]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError,'Missing.*components'):
                publish_encoder(directory,architecture='BERT',models=['components'],seeds=[0],
                    agreement=[],properties=[],acoustic=control,tolerance=1e-12,provenance={})
            self.assertFalse(list(Path(directory).rglob('*.png')))

    def test_export_bounds_series_and_fixed_sd(self):
        models=['components','components-acoustic-lambda-1','syllable-acoustic-lambda-1']
        rows=[dict(system=s,metric=m,mean=.8,sd=.03,training_seeds=3,support=[])
              for s in models for m in AXES]
        provenance={'source_digest':'a'*64,'tolerance':1e-12}
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            render_radar(out,'bilstm-alignment-pairs-dimsim-agreement-radar',
                         [[models[0],models[1]],[models[0],models[2]]],rows,title='DIMSIM agreement · BiLSTM',provenance=provenance)
            meta=json.loads((out/'bilstm-alignment-pairs-dimsim-agreement-radar.metadata.json').read_text())['resolved_data']
            self.check_bounds(meta,1)
            self.assertIsNone(meta['interval'])
            props=[dict(system=s,metric=m,mean=.8,sd=.03,support=[])
                   for s in models for m in ['Homophony','Polyphony']]
            render_properties(out,'BERT',models,props,provenance=provenance)
            meta=json.loads((out/'bert-homophony-polyphony.metadata.json').read_text())['resolved_data']
            self.check_bounds(meta,4/3)
            self.assertEqual(meta['series'],[models,models])
            self.assertTrue((out/'bert-homophony-polyphony.eps').read_bytes().startswith(b'%!PS'))

    def check_bounds(self,meta,aspect):
        a,b=meta['panel_bounds'];w,h=meta['figure_inches']
        self.assertAlmostEqual(a[0]+a[2]/2+b[0]+b[2]/2,1)
        self.assertAlmostEqual(a[2],b[2]);self.assertAlmostEqual(a[3],b[3])
        self.assertAlmostEqual(a[2]*w/(a[3]*h),aspect)


if __name__=='__main__':
    unittest.main()
