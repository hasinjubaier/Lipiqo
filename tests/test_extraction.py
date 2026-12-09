"""These are offline ingestion checks. They do not measure the future chatbot."""
import json
from pathlib import Path
import tempfile
import unittest

from src.extract import BOOK, extract


class ExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.out = Path(cls.temp.name)
        cls.records = extract(BOOK, cls.out)
        cls.named = {r['label']: r for r in cls.records if r['label']}

    def test_pages(self):
        pages = json.loads((self.out/'pages.json').read_text(encoding='utf8'))
        self.assertEqual([p['page'] for p in pages], list(range(1,49)))
        self.assertTrue(all(p['text'].strip() for p in pages))

    def test_sources(self):
        self.assertEqual(len(set(r['id'] for r in self.records)),len(self.records))
        for r in self.records:
            self.assertIn(r['type'], ['table','text','figure','formula'])
            self.assertTrue(1 <= r['page'] <= 48 and r['section'] and r['text'])
            self.assertEqual(bool(r['label']),r['type'] in ('table','figure'))

    def test_assets(self):
        self.assertEqual(len(self.named),33)
        html = (self.out/'review.html').read_text(encoding='utf8')
        for r in self.named.values():
            self.assertTrue((self.out/r['asset']).read_bytes().startswith(b'\x89PNG'))
            self.assertIn(r['asset'],html)
            self.assertTrue(r['caption'])

    def test_table_shapes(self):
        tabs = [r for r in self.records if r['type']=='table']
        self.assertEqual(len(tabs),15)
        self.assertEqual(sum(len(r['rows']) for r in tabs),71)
        for table in tabs:
            for row in table['rows']:
                self.assertEqual(len(row),len(table['columns']))
                self.assertTrue(all(row))

    def test_scale_column(self):
        table = self.named['Table A.1.1']
        self.assertEqual((table['page'],len(table['rows']),len(table['columns'])),(47,8,5))
        col = table['columns'].index('Scales to big data')
        self.assertEqual([r[0] for r in table['rows'] if r[col]=='slow'],['k-nearest neighbours','Kernel SVM'])
        self.assertIn('high-dimensional',table['rows'][6][-1])

    def test_ridge_lasso(self):
        t = self.named['Table 3.5.1']
        self.assertEqual(t['page'],18)
        row = next(r for r in t['rows'] if r[0]=='Sets weights exactly to zero')
        cells = dict(zip(t['columns'],row))
        self.assertEqual((cells['Ridge'],cells['Lasso']),('no','yes'))

    def test_confusion_matrix(self):
        table = self.named['Table 5.3.1']
        self.assertEqual(table['rows'][0][2],'False negative (FN)')
        self.assertEqual(table['rows'][1][1],'False positive (FP)')

    def test_decision_tree(self):
        r = self.named['Figure 7.1.1']
        self.assertEqual((r['page'],r['section']),(33,'7.1 Decision Trees'))
        paths = {tuple(s['answer'] for s in p['steps']):p['outcome'] for p in r['paths']}
        self.assertEqual(paths,{('yes','yes'):'Reject',('yes','no'):'Approve',
                                ('no','yes'):'Approve',('no','no'):'Reject'})
        self.assertIn('Debt ratio above 0.45?',r['text'])

    def test_plot_details(self):
        roc = self.named['Figure 5.3.1']['text']
        for term in ['0.86','0.95','k=15']:
            self.assertIn(term,roc)
        self.assertIn('46 parameters',self.named['Figure 8.1.1']['text'])

    def test_section_and_exercise_are_distinct(self):
        eq = next(r for r in self.records if r.get('equation')=='3.1.1')
        self.assertEqual(eq['section'],'3.1 The Linear Model')
        self.assertTrue(any(r['page']==19 and r['text'].startswith('3.1 Using') and
                            r['section'].startswith('Exercises') for r in self.records))

    def test_equations_and_examples(self):
        self.assertEqual([r['page'] for r in self.records if 'equation' in r],[11,13,15,20])
        items = [r for r in self.records if r.get('kind')=='worked_example']
        self.assertEqual([r['page'] for r in items],[11,16,21,22,26,30,31,40,44,45])
        self.assertTrue(all(len(r['text'])>150 for r in items))

    def test_house_price(self):
        r = next(r for r in self.records if 'model' in r)
        m = r['model']
        self.assertEqual(r['page'],16)
        self.assertEqual(r['unit'],'thousands of dollars')
        for area,age,price in [(70,5,179500),(100,20,220000)]:
            self.assertAlmostEqual(1000*(m['intercept']+area*m['area_m2']+age*m['age_years']),price)

    def test_wrong_input(self):
        bad = self.out/'wrong.pdf'
        bad.write_bytes(b'not the supplied book')
        with self.assertRaisesRegex(ValueError,'original 48-page'):
            extract(bad,self.out/'bad')

    def test_missing_pdf(self):
        with self.assertRaises(FileNotFoundError):
            extract(self.out/'missing.pdf',self.out/'bad')

    def test_hyphenation_cleanliness(self):
        p13_text = ' '.join(r['text'] for r in self.records if r['page'] == 13)
        self.assertIn('gradient-descent step', p13_text)
        self.assertNotIn('gradientdescent', p13_text)
        p10_text = ' '.join(r['text'] for r in self.records if r['page'] == 10)
        self.assertIn('corresponding eigenvalue', p10_text)
        self.assertNotIn('eigen-value', p10_text)
        t931 = self.named['Table 9.3.1']
        self.assertIn('eigen-decomposition', t931['rows'][3])

    def test_visual_reading_order_and_bbox(self):
        by_page = {}
        for r in self.records:
            bbox = r['bbox']
            self.assertEqual(len(bbox), 4)
            self.assertLess(bbox[0], bbox[2])
            self.assertLess(bbox[1], bbox[3])
            self.assertGreaterEqual(r['reading_order'], 1)
            by_page.setdefault(r['page'], []).append(r)
        for page_recs in by_page.values():
            orders = [r['reading_order'] for r in page_recs]
            self.assertEqual(orders, list(range(1, len(page_recs) + 1)))
            coords = [(r['bbox'][1], r['bbox'][0]) for r in page_recs]
            self.assertEqual(coords, sorted(coords))
        p15 = by_page[15]
        self.assertTrue(p15[0]['text'].startswith('3 Linear Models'))
        eq311_idx = next(i for i, r in enumerate(p15) if r.get('equation') == '3.1.1')
        self.assertIn('straight line:', p15[eq311_idx - 1]['text'])
        self.assertIn('With several features', p15[eq311_idx + 1]['text'])

    def test_roc_and_network_details(self):
        roc = self.named['Figure 5.3.1']
        self.assertEqual(roc['page'], 27)
        for term in ('Logistic regression', 'AUC 0.86', 'k-NN', 'k=15', 'AUC 0.95', 'random guessing'):
            self.assertIn(term.lower(), roc['text'].lower())
        net = self.named['Figure 8.1.1']
        self.assertEqual(net['page'], 39)
        for term in ('3 → 4 → 4 → 2', 'three inputs', 'two hidden layers of four units', 'two outputs', '46 parameters'):
            self.assertIn(term, net['text'])
