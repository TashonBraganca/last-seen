const pos=z=>{let [x,y]=z.split(':').map(Number);return [53+(x-17)*8.25,233-(y-83)*6.4]};
function map(s,m,blocked){
let html='<svg role="img" aria-label="Schematic rail corridor with camera states and zone probabilities" viewBox="0 0 800 365"><defs><pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse"><path d="M24 0H0V24" fill="none" stroke="#23363e"/></pattern></defs><rect width="800" height="365" fill="#09171d" rx="10"/><rect width="800" height="365" fill="url(#grid)"/>';
if(D.streets)html+='<path d="'+D.streets+'" stroke="#405760" stroke-width=".65" fill="none"/>';
html+='<polyline fill="none" stroke="#597580" stroke-width="5" points="'+D.stations.map(a=>pos(a.zone).join(',')).join(' ')+'"/>';
for(let [z,p] of Object.entries(m.prob))if(z!='outside'&&p>0){
let [x,y]=pos(z);html+='<circle cx="'+x+'" cy="'+y+'" r="'+(3+Math.sqrt(p)*98)+'" fill="#46ffc2" opacity="'+Math.min(.65,.08+5*p)+'"><title>'+z+' · '+pct(p)+'</title></circle>'}
D.cams.forEach(([id,z],i)=>{let [x,y]=pos(z),state=blocked&&id==='IR-07'?'offline':s.states[i];
let color=({day:'#ffc977',dusk:'#fa9565',night_colour:'#69bffa',infrared:'#a796ff',closed:'#667882',offline:'#45525b'})[state]||'#34434a';
html+='<circle cx="'+x+'" cy="'+y+'" r="2.1" fill="'+color+'"><title>'+id+' · '+state+'</title></circle>'});
D.stations.forEach(({zone,name},i)=>{let [x,y]=pos(zone),dy=[45,47,-49,75,-47,53,-49,45,42][i];html+='<circle cx="'+x+'" cy="'+y+'" r="5" stroke="#09171d" stroke-width="2" fill="white"/><text x="'+x+'" y="'+(y+dy)+'" text-anchor="middle" fill="#e8f4f4" font-size="14" font-family="system-ui">'+name+'</text>'});
let team=m.tasks.find(a=>a.kind==='field_check');if(team){let [x,y]=pos(team.zone);html+='<path d="M'+x+' '+y+'l35 -42h102" stroke="#ffd289" fill="none"/><rect x="'+(x+35)+'" y="'+(y-63)+'" width="103" height="21" rx="4" fill="#ffd289"/><text x="'+(x+42)+'" y="'+(y-48)+'" font-size="13" fill="#09171d">Team · '+team.zone+'</text>';html+='<path d="M'+x+' '+(y-10)+'l9 10 -9 10 -9 -10z" fill="none" stroke="#ffd289" stroke-width="3"/>'}
$('map').innerHTML=html+'</svg>'}
