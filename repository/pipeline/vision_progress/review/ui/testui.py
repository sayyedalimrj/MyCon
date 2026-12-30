from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path='/tmp/chromium',args=['--no-sandbox','--disable-dev-shm-usage'])
 for w,h in [(1280,800),(390,844)]:
  pg=b.new_page(viewport={'width':w,'height':h},reduced_motion="reduce")
  errors=[];pg.on('pageerror',lambda e:errors.append(str(e)))
  pg.goto(Path('MyCON_Defense_R4.html').resolve().as_uri())
  pg.wait_for_timeout(250)
  print(errors,pg.title(),flush=True)
  for i in range(7):
   pg.locator('nav button').nth(i).click(timeout=3000)
   pg.wait_for_timeout(250)
   print(i,pg.locator('h1').inner_text(),pg.evaluate('[document.body.scrollWidth-innerWidth,document.body.scrollHeight]'),flush=True)
   pg.screenshot(path=f'u{w}_{i}.png',full_page=True)
   if i==0:
    pg.locator('select').select_option('8');pg.wait_for_timeout(200)
    assert '۳۳٫۱' in pg.locator('.big').inner_text()
   if i==3:
    pg.locator('select').nth(1).select_option('wide')
   if i==4:
    pg.locator('select').nth(0).select_option('later');pg.wait_for_timeout(150)
    assert '۶۲' in pg.locator('.panel').inner_text()
  assert not errors,errors
 b.close()
