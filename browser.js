// The offline page uses only local data. The launcher enables the Python rankers.
const live=false;
const words = s => norm(s).match(/[a-zа-я0-9]+(?:[.,]\d+)?/gu)||[];
const byId = new Map(docs.map((d,i)=>[d[16],i]));
const [weights,prior]=/*W*/null;
const width=docs[0][20].length;
const lens=[],bmIndex=[new Map(),new Map()],postings=new Map();
const prefix=t=>t.slice(0,4);
const keyFor=(k,t)=>k+'|'+t;
let avg=0;
function buildIndex(){
  for(const [i,d] of docs.entries()){
    const ts=words(d[19]);
    lens.push(ts.length);avg+=ts.length;
    for(const [k,terms] of [ts,ts.map(prefix)].entries()){
      const counts=new Map();
      for(const term of terms)counts.set(term,(counts.get(term)||0)+1);
      for(const [term,n] of counts){
        if(!bmIndex[k].has(term))bmIndex[k].set(term,[]);
        bmIndex[k].get(term).push([i,n]);
      }
    }
    d[20].forEach((value,j)=>{
      const ts=words(value);
      for(const [k,terms] of [ts,ts.map(prefix)].entries()){
        for(const t of new Set(terms)){
          const key=keyFor(k,t);
          if(!postings.has(key))postings.set(key,[]);
          postings.get(key).push([i,j+k*width]);
        }
      }
    });
  }
  avg/=docs.length;
}
function lexical(keys,k){
  const scores=new Float64Array(docs.length);
  for(const t of keys){
    const list=bmIndex[k].get(t)||[],w=Math.log1p((docs.length-list.length+.5)/(list.length+.5));
    for(const [i,n] of list)scores[i]+=w*2.5*n/(n+1.5*(.25+.75*lens[i]/avg));
  }
  return scores;
}
function card(d,i){
  const p=d[18], dance=d[5]==='D';
  const stat=(label,value)=>'<span>'+label+'<b>'+value+'</b></span>';
  const segment=(n,col)=>stat(n+' · '+d[col]+'-е место',d[col+1].toFixed(2));
  let details=d[21].map(([t,url])=>'<p><b>'+esc(t)+'</b> '+link(url,'Источник ↗')+'</p>').join('');
  if(p){
    details+='<p>В произвольной · попыток четверных <b>'+p.quads+'</b> · падений <b>'+p.falls+'</b> · TES '+p.tes.toFixed(2)+' · PCS '+p.pcs.toFixed(2)+' · среднее σ оценок за компоненты '+p.spread.toFixed(3)+'</p><p class="codes">'+esc(d[17])+'</p>';
  }
  return '<article><div class="row"><span class="num">'+(i+1)+'</span><h2>'+esc(d[0])+'</h2><span class="pos">Место после первой части и в итоге &nbsp; '+d[6]+' → '+d[10]+'</span></div><p>'+esc(d[2])+' · '+discNames[d[5]]+' · '+esc(eventNames[d[4]])+' '+d[3]+'</p><div class="stats">'+segment(dance?(d[3]>=2019?'Ритм-танец':'Короткий танец'):'Короткая',6)+segment(dance?'Произвольный танец':'Произвольная',8)+stat('Итог · '+d[10]+'-е место',d[11].toFixed(2))+'</div>'+details+link(d[13],'Результаты турнира ↗')+(d[14]?link(d[14],'Протокол ISU ↗'):'')+'</article>';
}
function offline(q,method){
  if(!lens.length)buildIndex();
  const ts=words(q),keys=[ts,ts.map(prefix)].map(a=>[...new Set(a)].sort());
  const bm=lexical(keys[0],0),all=docs.map((d,i)=>i);
  if(method==='BM25')return all.filter(i=>bm[i]>0).sort((a,b)=>bm[b]-bm[a]||a-b).slice(0,200);
  const pre=lexical(keys[1],1);
  const a=Math.max(1e-8,...bm),b=Math.max(1e-8,...pre);
  const span=4*width,x=new Float32Array(span*docs.length);
  keys.forEach((list,k)=>list.forEach(t=>{
    const post=postings.get(keyFor(k,t))||[];
    const idf=Math.log((docs.length+1)/(new Set(post.map(r=>r[0])).size+1));
    for(const [i,col] of post){
      x[i*span+col]++;
      x[i*span+col+2*width]+=idf;
    }
  }));
  const scores=prior.map((w,i)=>{
    let s=w+weights[0]*bm[i]/a+weights[1]*pre[i]/b;
    for(let j=0;j<span;j++)s+=weights[2+j]*Math.log1p(x[i*span+j]);
    return s;
  });
  return all.sort((a,b)=>scores[b]-scores[a]||a-b).slice(0,200);
}
const examples=[
 ['Костюм','Девушка, выступавшая в красном платье на Олимпиаде 2018'],
 ['Музыка','Помню Амели и красное платье на Играх в Корее'],
 ['Мужчины','Кто катался под Игру престолов в Пхёнчхане?'],
 ['Танцы','Канадская пара с Мулен Руж на Олимпиаде 2018'],
 ['Космос','Кто танцевал под Daft Punk на Олимпиаде в Пекине?'],
 ['Кимоно','Японец в кимоно на Играх 2022'],
 ['Баллы','Малинин на ЧМ 2024']
];
const explain={
 'BM25':'Лексический поиск по полным словам.',
 'Offline':'Обученная линейная модель по тексту. Для MiniLM и RankNet запусти SkateSearch.command.',
 'MiniLM':'Сходство векторов запроса и документа.',
 'RRF':'Объединение трёх списков по позициям.',
 'Templates':'Сеть обучена только на шаблонных запросах.',
 'Linear':'Линейный ранжировщик с MiniLM и текстовыми признаками.',
 'V6':'Предыдущий RankNet. Общие данные и энкодер с новой моделью.',
 'Final':'RankNet v7 с поиском по частям слов и обучением на расширенной выборке.'
};
let ids=[],visible=0,last='',cache=null,request=0;
function showMore(){
 visible+=10;
 $('hits').innerHTML=ids.slice(0,visible).map((i,k)=>card(docs[i],k)).join('');
 $('loadMore').hidden=visible>=ids.length;
}
async function run(){
 const q=$('query').value.trim(),seq=++request,method=$('method').value||(live?'Final':'Offline');
 $('hits').innerHTML='';$('loadMore').hidden=true;$('how').textContent=explain[method];
 $('info').textContent=q?'Ищу…':'Введи запрос или выбери пример.';
 if(!q)return;
 try{
   if(live&&q!==last){
    const res=await fetch('/api/search?q='+encodeURIComponent(q));
    if(!res.ok)throw Error('HTTP '+res.status);
    const data=await res.json();if(seq!==request)return;
    cache=data;last=q;
   }
   ids=live?cache[method].map(id=>byId.get(id)):offline(q,method);
   $('info').innerHTML=ids.length?'<b>Результаты · '+ids.length+'</b><p>Порядок показывает оценку релевантности. Проверяй места и числа в карточках. Подробные протоколы есть у 1 149 произвольных программ.</p>':'Совпадений нет. Попробуй другую формулировку.';
   visible=0;showMore();
 }catch(e){if(seq===request)$('info').textContent='Поиск недоступен. Проверь окно SkateSearch.command.';console.error(e)}
}
$('method').innerHTML=(live?['Final','V6','BM25','MiniLM','RRF','Templates','Linear']:['Offline','BM25']).map(k=>opt(k,k==='Offline'?'Линейная модель':k)).join('');
$('method').onchange=run;
$('examples').innerHTML=examples.map(([t],i)=>'<button data-example="'+i+'">'+esc(t)+'</button>').join('');
$('examples').onclick=e=>{const el=e.target.closest('button');if(el){$('query').value=examples[+el.dataset.example][1];run()}};
$('ask').onsubmit=e=>{e.preventDefault();run()};
$('loadMore').onclick=showMore;
setMode('discover');$('query').value=examples[0][1];run();

const review=/*REVIEW*/null;
function inspectQueries(){
  const q=norm($('word').value),comparison=$('against').value||'BM25';
  const items=review.filter(([id,t,s,query,rule,a,b,r])=>{
    const rank=r.Final.findIndex(i=>a.includes(i));
    const quality=rank<0?'miss':rank===0?'first':'low';
    return id.startsWith($('batch').value||'public')&&[['style',s],['topic',t],['quality',quality]].every(([k,v])=>!$(k).value||$(k).value===v)&&norm(id+' '+query).includes(q);
  });
  const metric=m=>(items.reduce((acc,r)=>acc+r[8][m],0)/items.length).toFixed(3);
  $('nqueries').textContent=items.length?'Запросов '+items.length+' · Страница '+(page+1)+' из '+Math.ceil(items.length/10)+' · nDCG@10 для Final  '+metric('Final')+'  /  '+comparison+'  '+metric(comparison):'Ничего не найдено';
  $('qprev').disabled=!page;$('qnext').disabled=(page+1)*10>=items.length;
  $('judgments').innerHTML=items.slice(page*10,page*10+10).map(([id,t,source,query,rule,a,b,r,s,url])=>{
    function doc(i){
      const d=docs[i];
      return link(d[13],d[0])+' · '+esc(eventNames[d[4]])+' '+d[3]+' · '+discNames[d[5]]+' · №'+d[10]+' · '+d[11].toFixed(2)+(d[14]?' · '+link(d[14],'ISU PDF'):'')+d[21].map(([t,u])=>'<br>'+esc(t)+' '+link(u,'Источник')).join('');
    }
    const rank=r.Final.findIndex(i=>a.includes(i));
    const label=rank<0?'<em>Нет точного ответа в десятке</em>':'<strong>Первый точный на позиции '+(rank+1)+'</strong>';
    const list=m=>'<h3>'+m+' · nDCG@10 '+s[m].toFixed(3)+'</h3><ol>'+r[m].map(i=>'<li>'+(a.includes(i)?'<strong>2</strong>':b.includes(i)?'<em>1</em>':'0')+' &nbsp; '+doc(i)+'</li>').join('')+'</ol>';
    return '<article><small>'+id+' · '+(url?link(url,'Оригинал вопроса'):source==='authored'?'Свободная формулировка':'Шаблон')+' · '+label+'</small><details><summary>'+esc(query)+'</summary><p>'+esc(rule)+'</p><strong>Точные ответы</strong><p>'+a.map(doc).join('<br>')+'</p>'+(b.length?'<b>Частичные ответы</b><p>'+b.map(doc).join('<br>')+'</p>':'')+list('Final')+list(comparison)+'</details></article>';
  }).join('');
}
for(let id of ['style','topic','quality','word','batch','against'])$(id).oninput=()=>{page=0;inspectQueries()};
for(let id of ['qprev','qnext'])$(id).onclick=()=>{page+=id==='qprev'?-1:1;inspectQueries();$('bench').scrollIntoView()};
function populateMusic(){
 const event=$('typeMusic').value!=='season';
 $('yearMusic').innerHTML=opt('','Все сезоны')+[...new Set(catalog.filter(r=>Boolean(r[0])===event).map(r=>r[1]))].map(y=>opt(y,season(y))).join('');
 $('discMusic').innerHTML=opt('','Все дисциплины')+Object.entries(discNames).map(v=>opt(...v)).join('');
 $('yearMusic').value='';$('discMusic').value='';$('findMusic').value='';
}
function showMusic(){
 const event=$('typeMusic').value!=='season',y=+$('yearMusic').value,g=$('discMusic').value;
 const words=norm($('findMusic').value).split(/\s+/);
 const items=catalog.filter(([exact,year,disc,name,alias,nation,notes,ids])=>{
   if(Boolean(exact)!==event||(y&&year!==y)||(g&&disc!==g))return false;
   const d=docs[byId.get(ids[0])];
   const content=norm([name,alias,nation,discNames[disc],season(year),event?eventNames[d[4]]+' '+d[3]:'',...notes.map(n=>n[0])].join(' '));
   return words.every(t=>content.includes(t));
 });
 $('infoMusic').textContent='Найдено '+items.length+(items.length?' · Страница '+(page+1)+' из '+Math.ceil(items.length/12):'')+(event?' · Сведения относятся к указанному турниру.':' · Для этого сезона объявлена программа. Состав музыки на конкретном турнире не проверен.');
 $('cardsMusic').innerHTML=items.slice(page*12,page*12+12).map(([exact,year,disc,name,alias,nation,notes,ids])=>{
   const d=docs[byId.get(ids[0])];
   const label=exact?eventNames[d[4]]+' '+d[3]:'Анонс · '+season(year);
   return '<article><small>'+esc(label)+' · '+discNames[disc]+'</small><h2>'+esc(name)+'</h2><small>'+esc(nation)+'</small>'+notes.map(([note,url])=>'<p>'+esc(note)+'</p>'+link(url,'Источник ↗')).join('')+(exact?'<p>Место '+d[10]+' · '+d[7].toFixed(2)+' + '+d[9].toFixed(2)+' = <b>'+d[11].toFixed(2)+'</b></p>'+link(d[13],'Результаты ↗'):'')+'</article>';
 }).join('')||'<p>Попробуйте убрать часть слов или сменить раздел.</p>';
 $('prevMusic').disabled=page===0;$('nextMusic').disabled=(page+1)*12>=items.length;
}
populateMusic();
for(const id of ['findMusic','discMusic','yearMusic'])$(id).oninput=()=>{page=0;showMusic()};
$('typeMusic').oninput=()=>{page=0;populateMusic();showMusic()};
$('clearMusic').onclick=()=>{page=0;populateMusic();showMusic()};
for(const id of ['prevMusic','nextMusic'])$(id).onclick=()=>{page+=id==='prevMusic'?-1:1;showMusic();$('musicPanel').scrollIntoView()};
