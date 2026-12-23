"""Held-out two-module repairs from local NetworkX and SymPy snapshots."""
import ast
from pathlib import Path
from stage1_data import SITE, MARK

# Each pair spans different modules. All cases compare outputs against the
# unmodified functions on fresh inputs in the isolated repository worker.
NX=[
 ('algorithms.centrality.degree_alg','degree_centrality','g'),
 ('algorithms.cluster','average_clustering','g'),
 ('algorithms.chordal','is_chordal','g'),
 ('algorithms.components.connected','number_connected_components','g'),
 ('algorithms.boundary','node_boundary','g, [0,1]'),
 ('algorithms.cuts','cut_size','g, [0,1]'),
 ('algorithms.cluster','transitivity','g'),
 ('classes.function','density','g'),
 ('algorithms.distance_measures','diameter','g'),
 ('algorithms.efficiency_measures','global_efficiency','g'),
 ('algorithms.tree.recognition','is_tree','g'),
 ('algorithms.components.connected','is_connected','g'),
]
SY=[
 ('core.intfunc','num_digits','positive'),
 ('ntheory.digits','count_digits','positive'),
 ('utilities.iterables','rotate_left','rotation'),
 ('ntheory.multinomial','binomial_coefficients_list','small'),
 ('core.intfunc','integer_nthroot','roots'),
 ('utilities.iterables','rotate_right','rotation'),
 ('ntheory.digits','is_palindromic','positive'),
 ('utilities.iterables','is_palindromic','seq'),
 ('ntheory.multinomial','binomial_coefficients','small'),
 ('utilities.iterables','multiset','seq'),
 ('utilities.iterables','flatten','nested'),
 ('core.intfunc','isqrt','large')
]


def heldout():
    tasks=[]
    for pkg,entries in [('networkx',NX),('sympy',SY)]:
        for i in range(0,len(entries),2):
            files=[]
            for sub,name,mode in entries[i:i+2]:
                module=pkg+'.'+sub
                rel=module.replace('.','/')+'.py'
                tree=ast.parse((SITE/rel).read_text())
                f,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
                f.decorator_list=[]
                desc=(ast.get_docstring(f) or '').split('\n\n')[0][:230]
                if ast.get_docstring(f) is not None:
                    f.body.pop(0)
                assert isinstance(f.body[-1],ast.Return)
                original=ast.unparse(f)
                src=original.splitlines()
                assert src[-1].startswith('    return ')
                files.append(dict(path=rel,module=module,name=name,mode=mode,source=original,
                                  line=len(src)-1,description=desc))
            assert files[0]['path']!=files[1]['path']
            tasks.append(dict(id=f'{pkg}-{i//2:02}',origin=pkg,kind='repo',split='test',files=files,
                              prompt='Repair the missing return in both modules. Preserve their public behavior.'))
    return tasks
