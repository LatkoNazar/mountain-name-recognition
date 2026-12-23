// Label order is O, B-MOUNTAIN, I-MOUNTAIN. Use Unicode word boundaries.
function decode(text) {
 const tokens=Array.from(text.matchAll(/[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu));
 if(!tokens.length)return [];
 let score=[0,0,0], back=[];
 tokens.forEach(([word],i)=>{
  const low=word.toLowerCase(), keys=['bias','prefix:'+low.slice(0,3),'suffix:'+low.slice(-3)];
  if(!i)keys.push('first');
  if(i===tokens.length-1)keys.push('last');
  for(let j=Math.max(0,i-2);j<Math.min(tokens.length,i+3);j++){
   const t=tokens[j][0], k=(j-i)+':';
   keys.push(k+'word:'+t.toLowerCase());
   if(/^\p{Lu}/u.test(t))keys.push(k+'cap');
   if(/^\p{L}+$/u.test(t))keys.push(k+'alpha');
   if(t.toUpperCase()===t && t.toLowerCase()!==t)keys.push(k+'upper');
  }
  const prev=[];
  score=score.map((_,label)=>{
   const totals=score.map((x,k)=>x+(i?model.transition[k][label]:0));
   const best=Math.max(...totals);
   prev.push(totals.indexOf(best));
   return best+keys.reduce((x,key)=>x+(model.weights[key]?.[label]||0),0);
  });
  back.push(prev);
 });
 const tags=[];
 let current=score.indexOf(Math.max(...score));
 for(let i=back.length-1;i>=0;i--){tags[i]=current;current=back[i][current]}
 const found=[];
 tokens.forEach((token,i)=>{
  if(!tags[i])return;
  const end=token.index+token[0].length;
  if(tags[i]===1||!tags[i-1])found.push({start:token.index,end});
  else found.at(-1).end=end;
 });
 return found.map(({start,end})=>({text:text.slice(start,end),start:[...text.slice(0,start)].length,end:[...text.slice(0,end)].length,label:'MOUNTAIN'}));
}
