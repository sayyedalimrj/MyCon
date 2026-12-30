import unittest
from field_check import score
class Survey(unittest.TestCase):
 def setUp(self):
  self.r=dict(activity_id='fixture',unit='m2',design_qty='20',date_1='2025-01-01',date_2='2025-02-01',reference_qty_1='4',reference_qty_2='9',source_1='sample a',source_2='sample b',accepted_by='fixture',pred_pct_1='24',pred_pct_2='40')
 def test_delta(self):
  s=score([self.r],2)
  self.assertEqual(s['means']['delta_error'],9)
  self.assertEqual(s['means']['direction_ok'],1)
 def test_abstain(self):
  self.assertEqual(score([{**self.r,'pred_pct_2':''}],1)['paired'],0)
 def test_invalid(self):
  for key,val in [('date_2','2025-01-01'),('design_qty','0'),('source_1',''),('pred_pct_2','NaN')]:
   with self.assertRaises(ValueError):score([{**self.r,key:val}],2)
if __name__=='__main__':unittest.main()
