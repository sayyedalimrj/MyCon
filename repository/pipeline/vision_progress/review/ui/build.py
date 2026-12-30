from pathlib import Path
import base64,subprocess
def b(p):return base64.b64encode(Path(p).read_bytes()).decode()
subprocess.run(['node_modules/.bin/esbuild','app.jsx','--bundle','--minify','--define:process.env.NODE_ENV="production"','--outfile=app.js'],check=True)
css=Path('ui.css').read_text()
for w in (400,700):
 url=b(f'node_modules/@fontsource/vazirmatn/files/vazirmatn-arabic-{w}-normal.woff2')
 css+=f'@font-face{{font-family:Vazir;font-weight:{w};font-display:swap;src:url(data:font/woff2;base64,{url}) format("woff2")}}'
lic='\n'.join(Path('node_modules/'+s+'/LICENSE').read_text() for s in ['react','react-dom','@fontsource/vazirmatn'])
Path('MyCON_Defense_R5.html').write_text('<!doctype html><html dir="rtl" lang="fa"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MyCON | شواهد و تصمیم پیشرفت</title><style>'+css+'</style><div id="root"></div><script>'+Path('app.js').read_text().replace('</script','<\\/script')+'</script><!--'+lic.replace('--','—')+'--></html>')
