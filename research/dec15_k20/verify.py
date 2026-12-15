"""Two independent observation grids and a separate first-stage integral."""
from pathlib import Path
import json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parents[1]))
from check_costs import cost
from witsenhausen import evaluate,controller_from_spec

def main():
    d=json.loads((HERE/'controller.json').read_text('utf-8'))
    r=evaluate(controller_from_spec(d),.2,5.)
    if r.n_pieces!=155 or r.evaluator_version!='1.1.0':
        raise ValueError(r.to_dict())
    independent=[cost(.2,d,n,h) for n,h in ((9,.070),(13,.045),(16,.032))]
    print("reference",r.cost,"estimated error",r.error_estimate)
    print("independent",independent)
    if max(abs(r.cost-j) for j in independent)>5e-15:raise ValueError('integration disagreement')
    if abs(r.cost-0.1669223100955411)>1e-13:raise ValueError("outside fixed tolerance")
if __name__=='__main__':main()
