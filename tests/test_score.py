import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from grade_human import extract
from score_eval import paired, score_math

class Scoring(unittest.TestCase):
    def test_extract(self):
        block=chr(96)*3
        self.assertEqual(extract('intro\n'+block+'python\ndef f(): pass\n'+block+'\nend'),'def f(): pass\n')
        self.assertEqual(extract('def f(): pass'),'def f(): pass')
        self.assertEqual(extract(block+'python\ndef f():\n  ret'),'def f():\n  ret')

    def test_math(self):
        for answer,value in [(r'$\boxed{051}$',51), ('$$x + y = 123$$.',123), ('The answer is 0.',0),
                             (r'$\boxed{24}$ and $\boxed{56}$',56), ('The answer is 5.7',None),
                             ('Let the 22 values be',None), ('x = 1234',None), ('x = -2',None),
                             ('There are 123 apples.',None), ('',None), ('The value of x is $161$.',161),
                             (r'$N=32123 \equiv 123 \pmod{1000}$.',123), ('x is 14.23',None)]:
            self.assertEqual(score_math(dict(answer=answer,finish='stop'))[0],value)
            self.assertEqual(score_math(dict(answer=answer,finish='length'))[0],None)

    def test_pairs(self):
        a={0:True,1:False,2:False,3:False}
        b={0:False,1:True,2:True,3:False}
        result=paired(a,b)
        self.assertEqual((result['wins'],result['losses'],result['net']), (2,1,1))
        self.assertEqual(result['delta_pp'],25)
        self.assertEqual(paired(a,a)['exact_two_sided_p'],1)
        self.assertEqual(paired(dict.fromkeys(a,False),dict.fromkeys(a,True))['exact_two_sided_p'],0.125)
