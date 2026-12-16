const fs = require('fs'),vm = require('vm'), assert = require('assert');
const code=fs.readFileSync('results/SkateSearch.html','utf-8').split('<script>')[1].split('</script>')[0];
let nodes={};let context=vm.createContext({document:{getElementById(id){return nodes[id]??={value:'',classList:{toggle(){}},showModal(){}}}},console});
vm.runInContext(code,context);
const go=cmd=>vm.runInContext(cmd,context);
assert(nodes.hits.innerHTML.includes("Zagitova"));
const queries=['example','fresh','test','public'].flatMap(f=>fs.readFileSync('data/'+f+'.tsv','utf8').trim().split('\n').slice(1,51));
const rows=fs.readFileSync('results/search_top10.csv','utf8').trim().split('\n').slice(1);
let exact=0;
for(const line of queries){
 const [id,group,intent,q]=line.split('\t');
 for(const method of ['BM25','Offline']){
   const expected=rows.filter(l=>l.startsWith(id+','+method+',')).map(l=>l.split(',')[3]).join();
   const got=go('offline('+JSON.stringify(q)+','+JSON.stringify(method)+').slice(0,10).map(i=>docs[i][16]).join()');
   if(got!==expected)console.log(id,method,got,expected);
   else exact++;
 }
}
assert.equal(exact,queries.length*2);console.log('Matches',exact,'of',queries.length*2);
go("setMode('ws')");
for (let y=2011;y<=2026;y++)for(let d of 'MWPD'){
nodes.year.value=y;nodes.disc.value=d;go('render()');
assert((nodes.body.innerHTML.match(/<tr>/g)||[]).length>=10,[y,d])
}
go("setMode('all')");nodes.year.value=0;nodes.disc.value='';nodes.events.value='';nodes.q.value="Трусова";go('render()');assert(nodes.body.innerHTML.includes('Trusova'));nodes.q.value="4A";go('render()');assert(nodes.body.innerHTML.includes('Malinin'));console.log('64 tables and filters OK')
go("setMode('audit')");

const metrics=fs.readFileSync('results/metrics.csv','utf8').trim().split('\n').map(l=>l.split(','));
for(const [batch,slice] of [['public','public'],['fresh','fresh'],['test','original']]){
 nodes.batch.value=batch; nodes.batch.oninput();
 for (const method of ['Final','BM25','V6','NoChar']){
   nodes.against.value=method;nodes.against.oninput();
   const expected=metrics.find(r=>r[0]===slice&&r[2]===method);
   assert(nodes.nqueries.textContent.includes(Number(expected[3]).toFixed(3)));
 }
 if(batch==='public')assert(nodes.judgments.innerHTML.includes('Оригинал вопроса'));
}
nodes.batch.value='example';nodes.batch.oninput();assert(nodes.judgments.innerHTML.includes('Минкус'));
console.log('Evaluation tabs OK');
go("setMode('music')");
assert(nodes.infoMusic.textContent.includes('169'));
nodes.findMusic.value='Daft Punk';nodes.findMusic.oninput();assert(nodes.cardsMusic.innerHTML.includes('Chock'));
nodes.typeMusic.value='season';nodes.typeMusic.oninput();assert(nodes.infoMusic.textContent.includes('275'));
nodes.findMusic.value='Gladiator';nodes.findMusic.oninput();assert(nodes.cardsMusic.innerHTML.includes('Nakata'));assert(!nodes.cardsMusic.innerHTML.includes('Результаты ↗'));
console.log("Program catalog OK");
