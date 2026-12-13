const $=id=>document.getElementById(id), pct=p=>(p*100).toFixed(1)+'%';
const fmt=t=>[Math.floor(t/60)%24,Math.floor(t%60)].map(x=>String(x).padStart(2,'0')).join(':')+(t>=1440?' +1':'');
const labels={owner_query:'Query',field_check:'Field',footage_pull:'Footage',preserve:'Preserve'};
let D,S,busy=false,tab='owner_query';
function add(parent,text,cls='',tag='div'){
  const node=document.createElement(tag);
  node.className=cls;node.textContent=text;parent.append(node);return node;
}
function button(parent,text,fn,cls=''){
  const b=add(parent,text,cls,'button');b.onclick=fn;return b;
}
async function request(data){
  if(busy)return;
  busy=true;
  $('notice').textContent='Updating search…';
  try{
    const res=await (data?fetch('/command',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({...data,revision:S.revision})}):fetch('/state'));
    const state=await res.json();
    if(!res.ok)throw Error(state.error||'Request failed');
    S=state;render();$('notice').textContent='';
  }catch(e){$('notice').textContent=e.message+' · Refresh to reload saved state.'}
  finally{busy=false}
}
function list(){
  $('tabs').replaceChildren();$('actions').replaceChildren();
  for(const [key,name] of Object.entries(labels))
    button($('tabs'),name,()=>{tab=key;list()},key===tab?'on':'');
  S.actions.forEach((a,index)=>{
    if(a.kind!==tab)return;
    const r=add($('actions'),'','line row');
    const col=add(r,a.target);
    add(col,a.eta!=null?'Travel '+a.eta+' min':(a.cost!=null?a.cost.toFixed(1)+' review min · ':'')+Math.floor(a.deadline/60)+' h left','','small');
    const active=S.tasks.some(t=>t.kind===a.kind&&t.target.target===a.target&&['APPROVED','WITHDRAWAL_PENDING'].includes(t.state));
    if(active)add(r,'In register','mint');
    else button(r,'Approve',()=>request({op:'approve',index}));
  });
  if(!$('actions').children.length)add($('actions'),'No eligible actions in this window.','','p');
}
function render(){
  $('status').textContent=(S.simulated?'SIMULATED OWNER':'LOCAL OWNER API')+' / '+(S.placeholder?'PLACEHOLDER TABLES':'CALIBRATION LOADED');
  $('case').textContent='CASE '+S.case+' / '+S.elapsed+' MIN ELAPSED';
  $('clock').textContent=fmt(S.now);$('advance').disabled=S.elapsed>=360;
  map(S,{prob:S.probabilities,tasks:S.actions},false);
  $('outside').textContent='Outside / transit '+pct(S.probabilities.outside);
  for(const id of ['frame','zones','review','tasks','timeline'])$(id).replaceChildren();
  add($('frame'),Object.entries(S.frame.regime_probs).map(([k,p])=>k+' '+pct(p)).join(' · '),'','p');
  for(const [a,b,p] of S.frame.capture_hour_bins)add($('frame'),fmt(a*60)+' – '+fmt(b*60)+' · '+pct(p));
  for(const c of S.frame.cues)add($('frame'),c.name+' · '+c.value+(c.fragile?' (fragile)':'')+' · '+c.visible_in.join(', '),'','p');
  if(S.frame.clock_conflict)add($('frame'),'Camera clock conflicts with frame estimate','danger');
  for(const [z,p] of Object.entries(S.probabilities).filter(([z])=>z!=='outside').sort((a,b)=>b[1]-a[1]).slice(0,3)){
    const r=add($('zones'),D.stations.find(x=>x.zone===z)?.name||'Zone '+z,'line row');add(r,pct(p),'mint');
  }
  list();
  for(const e of [...S.events].reverse()){
    const c=e.payload;
    add($('timeline'),'#'+e.id+' · '+e.kind.replaceAll('_',' ')+' '+(e.cam_id||'')+(e.kind==='owner_reply'?' · '+c.count+' returned':''),'line');
    if(!['confirm','candidate'].includes(e.kind))continue;
    const r=add($('review'),'','line row');
    if(c.thumb_path){const img=add(r,'','','img');img.alt='Owner crop';img.src='/thumb/'+encodeURIComponent(c.thumb_path)}
    const col=add(r,e.cam_id+' · '+fmt(c.t_cam_clock)+' · '+c.regime);
    add(col,'Owner LR '+c.lr+' · '+c.height_px+' px · '+(c.in_conformal_list?'In review set':'Outside review set')+(c.simulated?' · Simulated':''),'','small');
    const buttons=add(r,'');
    if(e.kind==='candidate')button(buttons,'Confirm',()=>request({op:'confirm',id:e.id}));
    else add(buttons,'Confirmed','mint');
    button(buttons,e.kind==='candidate'?'Reject':'Retract',()=>request({op:'reject',id:e.id}));
  }
  if(!$('review').children.length)add($('review'),'No active leads. Approve a query to check a camera.','','p');
  for(const t of [...S.tasks].reverse()){
    const r=add($('tasks'),labels[t.kind]+' · '+t.target.target,'line row');
    add(r,t.state.replaceAll('_',' '),t.state==='WITHDRAWAL_PENDING'?'danger':'mint','small');
    if(t.state==='WITHDRAWAL_PENDING')button(r,'Acknowledge',()=>request({op:'ack',id:t.id}));
    if(t.state==='APPROVED')button(r,'Complete',()=>request({op:'done',id:t.id}));
  }
  if(!S.tasks.length)add($('tasks'),'No approvals yet.','','p');
}
async function init(){
  D=await (await fetch('/map')).json();
  for(const [id,z] of D.cams)add($('cam'),id+' · '+z,'','option').value=id;
  $('custom').onclick=()=>request({op:'review_negative',cam:$('cam').value,start_cam_clock:Number($('fromMin').value),end_cam_clock:Number($('toMin').value)});
  for(const [id,op] of Object.entries({advance:'advance',negative:'review_negative',offline:'camera_offline',refuse:'owner_refused',correct:'clock_ref'}))
    $(id).onclick=()=>request({op,cam:$('cam').value,offset:Number($('offset').value)});
  await request();
}
init().catch(e=>$('notice').textContent=e.message);
