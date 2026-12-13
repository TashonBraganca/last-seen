// Test dashboard rendering and actions against real Python states without sockets.
const fs=require('fs'), assert=require('node:assert/strict'),vm=require('vm');
const read=p=>fs.readFileSync(p,'utf8');
const html=read('demo/console.html');
class Element{
  children=[];
  append(e){this.children.push(e)}
  replaceChildren(){this.children=[]}
}
const elements=Object.fromEntries([...html.matchAll(/id="([^"]+)"/g)].map(m=>[m[1],new Element()]));
const document={getElementById:id=>elements[id],createElement:()=>new Element()};
const output=require('child_process').execFileSync(process.env.PYTHON || (process.platform==='win32'?'python':'python3'),['-c',`
from search.service import Case
import json
c=Case()
s=c.state()
print(json.dumps(s))
def run(op,**args):
    global s
    s=c.command(dict(op=op,revision=s['revision'],**args))
    print(json.dumps(s))
run('approve',index=next(i for i,a in enumerate(s['actions']) if a['kind']=='owner_query'))
run('confirm',id=s['events'][-1]['id'])
run('reject',id=s['events'][-1]['id'])
`],{encoding:'utf8'});
const states=output.trim().split(/\r?\n/).map(line=>JSON.parse(line));
let i=0;
async function fetch(url,opts){
  if(url==='/map')return {json:()=>JSON.parse(read('demo/scenario.json'))};
  if(opts)assert.equal(JSON.parse(opts.body).op,['approve','confirm','reject'][i-1]);
  return {ok:true,json:()=>states[i++]};
}
const context=vm.createContext({document,fetch});
const find=(e,title)=>e.textContent===title?e:e.children.map(c=>find(c,title)).find(Boolean);
(async()=>{
  await vm.runInContext(read('demo/map.js')+'\n'+read('demo/console.js'),context);
  assert.equal(elements.notice.textContent,'');
  assert.ok(elements.map.innerHTML.includes('<svg'));
  for(const label of ['Approve','Confirm','Retract']){
    const b=find(label==='Approve'?elements.actions:elements.review,label);
    assert.ok(b,label);
    await b.onclick();
    assert.equal(elements.notice.textContent,'');
  }
  assert.equal(i,4);
  console.log('Console render and review flow passed');
})().catch(e=>{console.error(e);process.exitCode=1});
