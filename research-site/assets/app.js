const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const root=document.documentElement,tb=$('#theme'),label=()=>tb.textContent=root.dataset.theme=='dark'?'☀ Light':'☾ Dark';label();
tb.onclick=()=>{const t=root.dataset.theme=='dark'?'light':'dark';root.dataset.theme=t;label();try{localStorage.setItem('theme',t)}catch(e){}if(parent!==window)parent.postMessage({theme:t},'*')};
const calm=matchMedia('(prefers-reduced-motion: reduce)').matches;
function press(group,el){group.forEach(b=>b.setAttribute('aria-pressed',b===el))}
function setBar(id,v){$('#'+id).style.width=Math.max(0,Math.min(100,v))+'%'}
if('IntersectionObserver'in window){const o=new IntersectionObserver(es=>es.forEach(e=>{if(e.isIntersecting){e.target.classList.add('in');o.unobserve(e.target)}}),{threshold:.05});$$('.reveal').forEach(e=>o.observe(e))}else $$('.reveal').forEach(e=>e.classList.add('in'));
$$('[data-count]').forEach(el=>{const t=+el.dataset.count,s=el.dataset.suffix||'';if(calm)return;let a=null;const f=n=>{a??=n;const p=Math.min(1,(n-a)/900);el.textContent=(t%1?(t*p).toFixed(1):Math.round(t*p))+s;if(p<1)requestAnimationFrame(f)};requestAnimationFrame(f)});