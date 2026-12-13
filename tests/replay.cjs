const fs=require('fs'),assert=require('assert');
const elements={slider:{value:16},failure:{value:'normal'}};
const document={getElementById(id){return elements[id]??={}}};
const source=fs.readFileSync('demo/index.html','utf8').split('<script>')[1].split('</script>')[0];
eval(source+`
const modes=D.steps[16].modes;
assert($('retention').innerHTML.includes(pct(1-modes.ours.pod)));
if(D.placeholder)assert.notEqual(modes.ours.tasks[0].zone,modes.fixed.tasks[0].zone);
for(let i=0;i<23;i++){
 $('slider').value=i
 for(let f of ['normal','offline','refused','clock','clothes','wrong']){
  $('failure').value=f
  $('ours').onclick()
  $('fixed').onclick()
  assert(!$('map').innerHTML.includes('NaN'))
  for(let k of Object.keys(labels))document.onclick({target:{dataset:{tab:k}}})
 }
}
$('reset').onclick()
$('confirm').onclick()
$('reject').onclick()
assert(pending)
document.onclick({target:{id:'ack',dataset:{}}})
assert(!pending)
console.log('Replay state checks passed')
`)
