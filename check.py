from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path=__import__('os').getenv('CHROME','/usr/bin/chromium'))
 p=b.new_page(viewport=dict(width=1360,height=900),offline=True)
 errors=[]
 p.on('pageerror',lambda e:errors.append(str(e)))
 p.goto(Path('index.html').resolve().as_uri())
 print(p.locator('aside').inner_text(),errors)
 p.screenshot(path='start.png')
 from scipy.stats import nbinom
 import json,random,time
 rng=random.Random(152)
 q=[dict(g=rng.randint(1,20),h=rng.randint(1,30),t=rng.randint(1,30),k=rng.randint(0,100)) for i in range(500)]
 m=json.load(open('model.json'))
 pred=p.evaluate('xs=>xs.map(c=>risk(c))',q)
 err=max(abs(nbinom.cdf(x['g']-1,m['shape']+x['k'],(m['rate']+x['t'])/(m['rate']+x['t']+x['h']))-v) for x,v in zip(q,pred))
 assert err<1e-10
 print('500 JS vs SciPy max error',err)
 alt=p.evaluate('xs=>xs.map(variable)',q)
 ref=[sum(w*nbinom.cdf(x['g']-1,m['shape']+x['k'],(m['rate']+x['t'])/(m['rate']+x['t']+x['h']*z)) for z,w in zip(m['multipliers'],m['weights'])) for x in q]
 err2=max(abs(a-b) for a,b in zip(ref,alt))
 assert err2<1e-10
 print('500 variable max error',err2)
 assert p.evaluate("cases.map(c=>c.p)")==p.evaluate("cases.map(c=>risk(c))")
 print('Cross-checking both optimizers with exhaustive enumeration')
 for record in p.evaluate("""()=>[0,1].flatMap(mode=>[0,1,2].flatMap(kind=>Array.from({length:30},(_,i)=>{
 let xs=cases.filter(c=>!kind||c.type===['','Cats','Dogs'][kind]).map(c=>({...c,p:mode?variable(c):risk(c)}));
 let sel=pick(xs,i+1,0);
 return [i+1,xs.map(c=>[c.g,c.p]),sel.reduce((s,c)=>s+c.g,0),sel.reduce((s,c)=>s+c.p,0)]
 })))"""):
  B,items,cost,v=record
  assert cost<=B
  best=max(sum(a[1] for j,a in enumerate(items) if mask>>j&1) for mask in range(1<<len(items)) if sum(a[0] for j,a in enumerate(items) if mask>>j&1)<=B)
  assert abs(v-best)<1e-10
 print('180 budget/pace/filter combinations PASS')
 p.click('#switch');assert p.evaluate('plan.map(c=>c.name)')==['Miso','Pip','Roti']
 p.screenshot(path='variable.png')
 p.click('[data-mode="1"]');assert p.locator('#policy').input_value()=='Smallest gap'
 p.click('#reset')
 print('planner ms per call',p.evaluate('''()=>{let t=performance.now();for(let i=0;i<10000;i++)pick(cases,8,0);return (performance.now()-t)/10000}'''))
 assert p.evaluate('plan.map(c=>c.name)')==['Miso','Kaya']
 for v in ['','0','2','-10','501','5.5']:
  p.fill('#money',v);assert not p.locator('#give').count()
 p.fill('#money','5');p.select_option('#kind',label='Dogs');assert not p.locator('#give').count()
 p.click('#reset')
 def shot(name):
  p.screenshot(path=name+'.png')
 p.click('#evidence');assert p.locator('#proof').is_visible()
 p.screenshot(path='evidence.png');p.keyboard.press('Escape')
 p.select_option('#policy',label='Smallest gap');shot('baseline')
 p.select_option('#policy',label='Risk-aware')
 p.fill('#money','35');shot('fresh')
 p.click('#reset')
 p.click('#give',click_count=2)
 assert p.evaluate('ledger.length')==1 and p.evaluate('total')==18
 shot('gift')
 assert 'RM90 gross' in p.inner_text('#detail')
 p.click('#desk');p.click('#sponsor summary');p.locator('#sponsor').scroll_into_view_if_needed();p.screenshot(path='sponsor.png')
 import csv
 with p.expect_download() as pending:
  p.click('#export')
 rows=list(csv.DictReader(pending.value.path().open()))
 assert len(rows)==6 and sum(int(c['released_RM']) for c in rows)==50
 assert sum(int(c['gift_RM']) for c in rows)==40
 assert sum(int(c['reserved_RM']) for c in rows)==55
 p.click('#back');p.fill('#money','500');p.click('#give')
 assert p.evaluate('done.size===6 && total===43')
 p.fill('#money','40');assert p.locator('#give').count()==0
 p.click('#reset');assert p.evaluate('total===0 && !done.size && !cases.some(c=>c.receipt)')
 print('CSV receipt, no double release, exhaustion and reset PASS')
 p.click('#reset')
 p.click('#lab summary');p.locator('#lab').scroll_into_view_if_needed()
 inputs=p.locator('#edit input')
 inputs.nth(3).fill('0');p.click('#apply');assert 'Zero days' in p.inner_text('#error')
 inputs.nth(3).fill('3');inputs.nth(2).fill('40');p.click('#apply')
 assert p.evaluate('cases[0].p')<0.01
 shot('lab')
 p.click('#reset')
 for w in (360,390,768,1024,1360):
  p.set_viewport_size(dict(width=w,height=860))
  assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),w
  p.click('#evidence')
  assert p.evaluate('document.querySelector("#proof").scrollWidth<=document.querySelector("#proof").clientWidth'),w
  p.keyboard.press('Escape')
  if w==390:p.screenshot(path='mobile.png',full_page=True)
 assert not errors,errors
 print('PASS offline, validation, no match, plan, duplicate, ledger, lab, viewport widths 360/390/768/1024/1360')
 b.close()
