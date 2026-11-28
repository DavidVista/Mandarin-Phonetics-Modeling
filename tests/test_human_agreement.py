"""Human-rating regression, shared support and offline SDK contracts."""
import itertools
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'src'))
from phonetics.research.human_agreement import evaluate, load_source, publish, SOURCE_PIN
from phonetics.evaluation.dimsim import DimsimDistance
from phonetics.pinyin import parse_components
from phonetics.execution import sdk_files


class HumanAgreementTests(unittest.TestCase):
    def source(self):
        readings, _, _ = load_source()
        return sorted({p for p in readings.values() if parse_components(p).initial})

    def test_dimsim_regression_and_coverage(self):
        labels = self.source()
        metric = DimsimDistance()
        matrix = np.zeros((len(labels), len(labels)))
        for i,j in itertools.combinations(range(len(labels)),2):
            matrix[i,j] = matrix[j,i] = metric(labels[i],labels[j])
        rows, pairs = evaluate(labels, [matrix], ['DIMSIM'], seed=0, tolerance=1e-12)
        selected = {r['metric']:r for r in rows if r['sample']=='91'}
        self.assertAlmostEqual(selected['Spearman']['value'], .5981554096164162)
        self.assertEqual({k:(selected[k]['total'],selected[k]['comparisons']) for k in
            ['Controlled match','Trade-off','Same mask','Same mask 000','Same mask others']},
            {'Controlled match':(62,62),'Trade-off':(50,50),'Same mask':(550,538),
             'Same mask 000':(518,507),'Same mask others':(32,31)})
        rho = next(r for r in rows if r['sample']=='378' and r['metric']=='Spearman')
        self.assertAlmostEqual(rho['value'], .7789296991337905)
        self.assertEqual(len(pairs),378+91)

    def test_missing_reading_ties_and_diagnostic_diagonal(self):
        labels = self.source()[:-1]
        matrix = np.zeros((len(labels),len(labels)))
        np.fill_diagonal(matrix,np.nan)
        rows,pairs = evaluate(labels,[matrix],['model'],seed=3,tolerance=1e-12)
        self.assertTrue(all(r['missing_readings'] for r in rows))
        self.assertTrue(all(r['value']==.5 for r in rows if r['metric']!='Spearman' and r['comparisons']))
        self.assertTrue(all(r['distance']==0 for r in pairs if r['reading_left']==r['reading_right']))
        self.assertTrue(np.isnan(matrix.diagonal()).all())
        self.assertTrue(all(r['value'] is None for r in rows if r['metric']=='Spearman'))

    def test_identity_alignment_and_symmetric_validation(self):
        labels=['fu1','fu2','tai1']
        d=np.array([[0.,1.,2.],[1.,0.,3.],[2.,3.,0.]])
        a,_=evaluate(labels,[d],['m'],seed=0,tolerance=1e-12)
        order=[2,0,1]
        b,_=evaluate([labels[i] for i in order],[d[np.ix_(order,order)]],['m'],seed=0,tolerance=1e-12)
        self.assertEqual(a,b)
        d[0,1]=9
        with self.assertRaises(ValueError): evaluate(labels,[d],['m'],seed=0,tolerance=1e-12)

    def test_offline_sdk_preserves_source_bytes_and_canonical_copy(self):
        from phonetics.research.rating_source import read_human_source
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name,body in sdk_files().items():
                if name.startswith('research/human_source/'):
                    target=root/Path(name).name;target.write_bytes(body.encode('utf-8'))
                    original=PROJECT/'datasets/phonology-rating-similarity/li-2022-v1'/target.name
                    self.assertEqual(original.read_bytes(),target.read_bytes())
            self.assertEqual(read_human_source(root,SOURCE_PIN)[1],SOURCE_PIN)

    def test_generated_sdk_loads_ratings_without_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, body in sdk_files().items():
                target = root/'phonetics'/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body.encode('utf-8'))
            result = subprocess.run([sys.executable, '-I', '-c',
                'import sys; sys.path.insert(0, sys.argv[1]); '
                'from phonetics.research.human_agreement import load_source; '
                'from phonetics.research.rating_source import source_root; '
                'r,s,_=load_source(); assert len(r)==34 and len(s)==561; '
                'assert source_root().name=="human_source"', str(root)],
                cwd=root, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_active_profiles_use_geometry_diagnostics_only(self):
        from phonetics.pipeline import load_config
        from phonetics.execution import WORKFLOWS
        from phonetics.workflows import PATH_FIELDS, PARAMETERS
        legacy = 'dimsim-human-agreement'
        self.assertNotIn(legacy, WORKFLOWS)
        self.assertNotIn(legacy, PATH_FIELDS)
        self.assertNotIn(legacy, PARAMETERS)
        for profile in ('local', 'notebook'):
            for architecture in ('bilstm', 'bert'):
                path = PROJECT/f'configs/{profile}/experiment.{architecture}.json'
                load_config(path)
                config = json.loads(path.read_text(encoding='utf-8'))
                self.assertTrue(config['encoder_geometry']['human_agreement'])
                jobs = config['analysis']
                self.assertNotIn(legacy, [job['workflow'] for job in jobs])
                if architecture == 'bilstm':
                    reference = next(job for job in jobs if job['workflow']=='reference-geometry')
                    self.assertTrue(reference['parameters']['human_agreement'])

    def test_publish_offline_page_and_seed_summary(self):
        labels=self.source()
        rows,pairs=evaluate(labels,[np.zeros((14,14))],['model'],seed=0,tolerance=1e-12)
        rows2,pairs2=evaluate(labels,[np.zeros((14,14))],['model'],seed=1,tolerance=1e-12)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'human'
            publish(root,rows+rows2,pairs+pairs2,systems=['model'],seeds=[0,1],title='BiLSTM',
                    tolerance=1e-12,inputs={})
            payload=json.loads((root/'results.json').read_text())
            self.assertEqual(payload['summary'][1]['sd'],0)
            self.assertEqual(payload['summary'][1]['valid_seed_views'],2)
            self.assertNotIn('seeds',payload['summary'][1])
            html=(root/'human_agreement.html').read_text()
            self.assertIn('nonzero',html)
            self.assertNotIn('@@DATA@@',html)
            self.assertTrue((root/'summary.csv').exists())

    def test_empty_support_writes_downloadable_tables(self):
        rows,pairs=evaluate(['ba1'],[np.zeros((1,1))],['model'],seed=0,tolerance=1e-12)
        self.assertFalse(pairs)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'human'
            publish(root,rows,pairs,systems=['model'],seeds=[0],title='BERT',tolerance=1e-12,inputs={})
            self.assertIn('human_distance',(root/'pairs.csv').read_text(encoding='utf-8'))
            self.assertTrue(all(r['value'] is None for r in rows))

    def test_publishing_rejects_unmatched_support(self):
        labels=self.source()
        rows,pairs=evaluate(labels,[np.zeros((14,14))],['model'],seed=0,tolerance=1e-12)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'support differs'):
                publish(Path(folder)/'human',rows,pairs,systems=['model'],seeds=[0,1],title='BERT',tolerance=1e-12,inputs={})

    def test_fixed_source_summary_counts_views_without_sd(self):
        labels=self.source()
        first,pairs=evaluate(labels,[np.zeros((14,14))],['pretrained-bert'],seed=0,tolerance=1e-12)
        second,pairs2=evaluate(labels,[np.zeros((14,14))],['pretrained-bert'],seed=1,tolerance=1e-12)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'human'
            publish(root,first+second,pairs+pairs2,systems=['pretrained-bert'],seeds=[0,1],title='BERT',
                    tolerance=1e-12,inputs={},deterministic=['pretrained-bert'],forests=True)
            payload=json.loads((root/'results.json').read_text(encoding='utf-8'))
            defined=[r for r in payload['summary'] if r['mean'] is not None]
            self.assertTrue(all(r['valid_seed_views']==2 and r['sd'] is None for r in defined))
            self.assertTrue(all(r['training_seeds']==0 for r in defined))
            self.assertEqual(payload['policy']['primary_sample'],'91')
            self.assertFalse((root/'figures').exists())
