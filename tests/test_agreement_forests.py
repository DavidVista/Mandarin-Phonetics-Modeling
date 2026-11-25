"""Forest metadata, stable colours and independent report controls."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from phonetics.visualization.agreement_forests import METRICS, model_order, render_forest
from phonetics.visualization.geometry_style import system_color
from phonetics.visualization.human_agreement import render_page


class AgreementForestTests(unittest.TestCase):
    def test_export_retains_colours_fixed_sources_and_interval_contract(self):
        models=['pretrained-bert','components-acoustic-lambda-1','components']
        scores={(s,m):(.6,.03) for s in [*models,'DIMSIM'] for m in METRICS}
        scores['components','Spearman']=(None,None)
        with tempfile.TemporaryDirectory() as folder:
            render_forest(folder,scores,models=models,architecture='BERT',reference='Human',seeds=[0,1,2],
                          provenance={'source_digest':'a'*64},support='378 character pairs')
            root=Path(folder)
            metadata=json.loads((root/'human-agreement-forest.metadata.json').read_text(encoding='utf-8'))
            data=metadata['resolved_data']
            self.assertEqual(data['model_order'],['components','components-acoustic-lambda-1','pretrained-bert'])
            self.assertEqual(data['model_colors'],{s:system_color(s) for s in models})
            self.assertTrue(all(r['sd'] is None for r in data['values'] if r['system']=='pretrained-bert'))
            self.assertEqual(data['human_sample'],'378')
            self.assertTrue(data['dimsim_benchmark_line'])
            self.assertTrue((root/'human-agreement-forest.png').read_bytes().startswith(b'\x89PNG'))
            self.assertTrue((root/'human-agreement-forest.eps').read_bytes().startswith(b'%!PS'))
            self.assertTrue((root/'human-agreement-forest.csv').exists())
            self.assertEqual(model_order(list(reversed(models))),data['model_order'])

    def test_reference_page_omits_seed_control_encoder_keeps_it(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'page.html'
            base={'systems':['DIMSIM'],'seeds':[0], 'metrics':[], 'summary':[], 'model_coverage':[], 'tolerance':1e-12}
            render_page(path,{**base,'title':'Reference models'})
            html=path.read_text(encoding='utf-8')
            self.assertNotIn('id="view"',html)
            self.assertIn('are fixed and have no seed variation',html)
            render_page(path,{**base,'title':'BERT'})
            self.assertIn('id="view"',path.read_text(encoding='utf-8'))

    def test_embedded_json_cannot_terminate_script(self):
        value='</script><img src=x onerror=alert(1)>'
        data={'title':'BERT','inputs':{'path':value},'systems':[], 'seeds':[0], 'metrics':[], 'summary':[], 'model_coverage':[], 'tolerance':1e-12}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'page.html'
            render_page(path,data)
            html=path.read_text(encoding='utf-8')
            self.assertNotIn(value,html)
            self.assertEqual(html.count('</script>'),1)
            embedded=html.split('const D=',1)[1].split(';\nconst el=',1)[0]
            self.assertEqual(json.loads(embedded)['inputs']['path'],value)
