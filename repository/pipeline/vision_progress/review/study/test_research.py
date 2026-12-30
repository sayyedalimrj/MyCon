import unittest,math,itertools,xml.etree.ElementTree as ET
from evaluate import ROOT,decide
from paired import read,bounds,direction
from schedule import ledger,NS

class Review(unittest.TestCase):
 def test_equal_scale_caps(self):
  self.assertEqual(decide(.45,[0]*7)[2],75)
  self.assertEqual(decide(.03,[0]*7)[2],10)
  with self.assertRaises(ValueError): decide(.45,[1,0,1,1,1,1,1])
 def test_paired_grid(self):
  def profile(k):return {f's{d}':int(d>=k) for d in [50,75,100]}
  # Enumerate 4^4 two-component pairs and independently enumerate all 3^2 fixed choices.
  for a,b,c,d in itertools.product([50,75,100,120],repeat=4):
   x={'1':profile(a),'2':profile(b)};y={'1':profile(c),'2':profile(d)}
   q=bounds(x,y)
   z=[int(i>=c)-int(i>=a)+int(j>=d)-int(j>=b) for i,j in itertools.product([50,75,100],repeat=2)]
   self.assertEqual((q['paired_lo'],q['paired_hi']),(min(z),max(z)))
   rev=bounds(y,x)
   self.assertEqual(q['paired_lo'],-rev['paired_hi'])
 def test_ambiguous(self):
  self.assertIsNone(direction(0,1)); self.assertIsNone(direction(-2,0))
  with self.assertRaises(ValueError):bounds({'a':{}},{'b':{}})
 def test_same_size(self):
  rows=read(ROOT/'out/pairs.csv')
  a=[v for v in rows if v['kind']=='stage' and v['grid']=='primary']
  self.assertEqual(len(a),14)
  self.assertEqual(sum(int(v['reference'])>0 for v in a),14)
  top=sorted(a,key=lambda v:-abs(int(v['fixed'])/int(v['n'])))[:8]
  self.assertEqual(sum(int(v['fixed'])<0 for v in top),1)
  self.assertEqual(sum(v['paired']=='1' for v in a),8)
  self.assertEqual(sum(v['paired']=='-1' for v in a),0)
 def test_ledger(self):
  a=read(ROOT/'out/ledger.csv')
  for v in a:
   self.assertAlmostEqual(sum(float(v[t]) for t in ['supported','disputed','unmapped','blind','inconclusive']),float(v['weight']))
  self.assertEqual(len(a),13)
  self.assertAlmostEqual(sum(float(v['supported']) for v in a),12.557360675240636)
 def test_xml(self):
  src=ET.parse(ROOT/'data/baseline.xml').getroot();dst=ET.parse(ROOT/'out/MyCON_Review_R4.xml').getroot()
  def values(t):return [(x.tag,x.text) for x in t.iter() if x.tag in [NS+i for i in ['PercentComplete','Start','Finish','ActualStart','ActualFinish','PhysicalPercentComplete','PredecessorUID','Duration','UID','CalendarUID']]]
  self.assertEqual(values(src),values(dst))
  self.assertEqual(len(dst.findall('.//'+NS+'PhysicalPercentComplete')),0)
  self.assertEqual(sum(e.text=='188743769' for e in dst.find(NS+'Tasks').iter(NS+'FieldID')),6)
 def test_budget(self):
  t=read(ROOT/'out/decisions.csv')
  self.assertEqual(len(t),5002)
  b=[v for v in t if v['split']=='uc3' and v['75']=='1']
  marked=[v for v in b if int(v['order_sensitivity'])<=sum(x['scene']==v['scene'] for x in b)//5]
  self.assertEqual((len(marked),sum(i['truth']=='0' for i in marked)),(547,545))
if __name__=='__main__':unittest.main()
