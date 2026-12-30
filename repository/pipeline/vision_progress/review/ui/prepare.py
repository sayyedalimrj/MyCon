"""Generate study dashboards; the scan stays on the owner's machine."""
import json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
def read(name):return json.loads((here/'../study'/name).read_text())
view=json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv)>1 else {}
period=read('out/temporal.json')
data=dict(pts=view.get('pts',''),surface=view.get('surface',''),ledger=read('out/ledger.json'),
          pairs=period['pairs'],summary=period['summary'],review=read('out/report.json')['review'],
          learning=read('out/learning.json'),sources=read('sources.json'))
(here/'inputs.json').write_text(json.dumps(data,ensure_ascii=False))
