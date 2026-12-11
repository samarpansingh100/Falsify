(() => {
  const analysis = globalThis.FalsifyAnalysis;
  const cards = '[data-hook="review"]';
  const scopeSelector = '#customer-reviews, #reviewsMedley, #cm_cr-review_list, [data-hook="review-list"]';
  let snapshot, signature, route, dismissed = false, timer, selection = '';
  let selectedEvidence;
  const host = document.createElement('div');
  host.style.cssText = 'all:initial;position:fixed;inset:0;pointer-events:none;z-index:2147483647';
  const root = host.attachShadow({mode:'closed'});
  const css = document.createElement('link');
  css.rel = 'stylesheet'; css.href = chrome.runtime.getURL('glass.css');
  const make = (tag, content, cls) => {
    const element = document.createElement(tag);
    if (content !== undefined) element.textContent = content;
    if (cls) element.className = cls;
    return element;
  };
  function button(label, action, cls) {
    const el = make('button',label,cls); el.type = 'button';
    el.addEventListener('click',action); return el;
  }
  const widget = make('div',undefined,'widget glass');
  widget.hidden = true;
  const label = make('strong','Falsify');
  const count = make('span','', 'count');
  const summary = make('span','', 'small');
  const open = button('',show,'open');
  open.setAttribute('aria-label','Open Falsify review report');
  const arrow = make('span','\u2197','arrow'); arrow.setAttribute('aria-hidden','true');
  open.append(label,arrow,count,summary);
  const dismiss = button('\u00d7',()=>{dismissed=true; widget.hidden=true;},'dismiss');
  dismiss.setAttribute('aria-label','Dismiss Falsify widget');
  widget.append(open,dismiss);
  const dialog = make('dialog',undefined,'glass report');
  const heading = make('h1','Review patterns');
  heading.id = 'falsify-report-title';
  dialog.setAttribute('aria-labelledby',heading.id);
  const close = button('Close',()=>hide(),'pill');
  const header = make('header');
  const title = make('div'); title.append(make('span','Falsify','brand'),heading);
  header.append(title,close);
  const product = make('p',undefined,'product');
  const coverage = make('p',undefined,'coverage');
  const grid = make('div',undefined,'grid');
  const detail = make('section',undefined,'details panel');
  const status = make('p',undefined,'status');
  status.setAttribute('role','status');
  dialog.append(header,product,coverage,grid,detail,status);
  root.append(css,widget,dialog);
  document.documentElement.append(host);

  function extract() {
    const text = (el,selector) => el.querySelector(selector)?.textContent.trim() || '';
    return [...document.querySelectorAll(cards)].flatMap(el => {
      const id = el.id || el.getAttribute('data-review-id') || el.querySelector('[data-review-id]')?.getAttribute('data-review-id');
      if (!id) return [];
      return [{id,element:el,text:text(el,'[data-hook="review-body"]'),
        day:analysis.day(text(el,'[data-hook="review-date"]'))}];
    });
  }
  function scope() {
    const first = document.querySelector(cards);
    return first?.closest(scopeSelector) || document.querySelector(scopeSelector) ||
      first?.parentElement;
  }
  // User placement is local to this product in this tab.
  let pinned, drag, recoil=0, visual, ignorePointerClick=false;
  const gap=12;
  const bounds=()=>({
    x:Math.max(gap,innerWidth-widget.offsetWidth-gap),
    y:Math.max(gap,innerHeight-widget.offsetHeight-gap)
  });
  const constrain=(p,b=bounds())=>({x:Math.min(b.x,Math.max(gap,p.x)),y:Math.min(b.y,Math.max(gap,p.y))});
  function position(p) {
    visual=p;
    widget.style.left=p.x+'px'; widget.style.top=p.y+'px'; widget.style.right='auto';
  }
  function cancelRecoil() {
    cancelAnimationFrame(recoil); recoil=0;
  }
  function resetPlacement() {
    cancelRecoil();
    if(drag) endDrag(null,true);
    pinned=undefined; visual=undefined; ignorePointerClick=false;
  }
  function rubber(delta) {
    return Math.sign(delta)*11*(1-Math.exp(-Math.abs(delta)/70));
  }
  function settle(from,to) {
    cancelRecoil();
    if(motion.matches || (Math.abs(from.x-to.x)<.2 && Math.abs(from.y-to.y)<.2)){
      position(to); return;
    }
    const start=performance.now();
    function tick(now) {
      const t=(now-start)/1000;
      if(t>=.43 || widget.hidden || dialog.open) { recoil=0; position(to); return; }
      const spring=Math.exp(-12*t)*(Math.cos(24*t)+.5*Math.sin(24*t));
      position({x:to.x+(from.x-to.x)*spring,y:to.y+(from.y-to.y)*spring});
      recoil=requestAnimationFrame(tick);
    }
    recoil=requestAnimationFrame(tick);
  }
  function startDrag(e) {
    if(!e.isPrimary || e.button!==0 || dialog.open || widget.hidden || drag)return;
    ignorePointerClick=false;
    cancelRecoil();
    const rect=widget.getBoundingClientRect();
    drag={id:e.pointerId,sx:e.clientX,sy:e.clientY,x:rect.left,y:rect.top,moved:false};
    if(open.setPointerCapture)open.setPointerCapture(e.pointerId);
  }
  function moveDrag(e) {
    if(!drag || e.pointerId!==drag.id)return;
    const dx=e.clientX-drag.sx,dy=e.clientY-drag.sy;
    if(!drag.moved && Math.hypot(dx,dy)<6)return;
    drag.moved=true; widget.classList.add('dragging');
    const raw={x:drag.x+dx,y:drag.y+dy};
    pinned=constrain(raw);
    if(e.cancelable)e.preventDefault();
    position(motion.matches?pinned:{
      x:pinned.x+rubber(raw.x-pinned.x), y:pinned.y+rubber(raw.y-pinned.y)
    });
  }
  function endDrag(e,instant=false) {
    if(!drag || (e && e.pointerId!==drag.id))return;
    const {id,moved}=drag; drag=undefined;
    widget.classList.remove('dragging');
    if(open.hasPointerCapture(id))open.releasePointerCapture(id);
    if(moved){
      ignorePointerClick=true;
      if(instant)position(pinned);
      else settle(visual,pinned);
    } else if(pinned)position(pinned);
  }
  open.addEventListener('pointerdown',startDrag);
  addEventListener('pointermove',moveDrag,{capture:true,passive:false});
  addEventListener('pointerup',endDrag,true);
  addEventListener('pointercancel',e=>endDrag(e,true),true);

  open.addEventListener('click',e=>{
    if(!ignorePointerClick || !e.detail)return;
    ignorePointerClick=false; e.preventDefault(); e.stopImmediatePropagation();
  },true);
  open.setAttribute('aria-keyshortcuts','Alt+ArrowLeft Alt+ArrowRight Alt+ArrowUp Alt+ArrowDown');
  open.title='Click to open; drag to move';
  open.addEventListener('keydown',e=>{
    const d={ArrowLeft:[-20,0],ArrowRight:[20,0],ArrowUp:[0,-20],ArrowDown:[0,20]}[e.key];
    if(!e.altKey || !d)return;
    e.preventDefault();
    cancelRecoil();
    const rect=widget.getBoundingClientRect();
    pinned=constrain({x:rect.left+d[0],y:rect.top+d[1]});
    position(pinned);
  });

  function place() {
    const rect = scope()?.getBoundingClientRect();
    const hidden=dismissed || !rect || rect.bottom < 60 || rect.top >= innerHeight - 80;
    if(drag && !dismissed)return;
    widget.hidden=hidden;
    if(hidden){ cancelRecoil(); return; }
    if(pinned){
      pinned=constrain(pinned);
      if(!recoil)position(pinned);
      return;
    }
    const trailing=innerWidth-rect.right;
    const y=trailing>=176?rect.top+8:rect.bottom-widget.offsetHeight;
    position(constrain({x:bounds().x,y}));
  }

  function refresh() {
    const asin = document.querySelector('#ASIN, input[name="ASIN"]')?.value || '';
    const url = location.pathname + '|' + asin;
    if (route !== url) {
      resetPlacement(); route=url; dismissed=false; selection=''; selectedEvidence=undefined; signature=undefined;
      if (dialog.open) hide(null,true);
    }
    const rows = extract();
    const next = JSON.stringify(rows.map(({id,text,day})=>[id,text,day]));
    if (next !== signature) {
      const restore = dialog.open ? root.activeElement?.dataset.focusKey : null;
      signature=next; snapshot=analysis.analyze(rows);
      count.textContent = snapshot.unique ? String(snapshot.unique) : '—';
      summary.textContent = snapshot.unique ? 'loaded reviews' : 'No loaded reviews';
      if (dialog.open) render(restore);
    }
    place();
  }
  function schedule() { clearTimeout(timer); timer=setTimeout(refresh,120); }
  function keyed(label, action, key, cls='pill') {
    const control=button(label,action,cls);
    control.dataset.focusKey=key;
    return control;
  }
  function jump(id) {
    const row = extract().find(item=>item.id===id);
    if (!row) { status.textContent='That review is no longer loaded. Its excerpt is still shown above.'; return; }
    hide(row.element,true);
  }
  function showRows(title,rows) {
    detail.replaceChildren(make('h2',title));
    if (!rows?.length) {
      detail.append(make('p','Choose a wording group or the date window to see the corresponding reviews.'));
      return;
    }
    rows.forEach((row,i)=>{
      const entry=make('article');
      entry.append(make('p',row.text ? row.text.slice(0,420)+(row.text.length>420?'…':'') : 'Review text is unavailable.'));
      entry.append(keyed('Jump to original',()=>jump(row.id),'review-'+i));
      detail.append(entry);
    });
  }
  function selectEvidence(key,title,rows) {
    selection=key;
    selectedEvidence={title,rows};
    status.textContent='';
    showRows(title,rows);
  }
  function render(restore) {
    const info = snapshot;
    product.textContent = document.querySelector('#productTitle')?.textContent.trim() || 'Amazon India';
    coverage.textContent = info.unique ? info.unique+' loaded reviews · '+info.eligible+' with enough text · '+info.dated+' dated' :
      'Insufficient evidence. Open the reviews section or load more reviews to see patterns.';
    grid.replaceChildren(); status.textContent='';
    detail.hidden = !info.unique;
    if (!info.unique) return;
    const wording=make('section',undefined,'panel');
    wording.append(make('h2','Shared wording'),make('p',info.eligible ?
      info.repeated+' of '+info.eligible+' eligible reviews share wording.' : 'Too little review text to compare.'),
      make('p','Shared wording can come from product descriptions or similar experiences.','muted'));
    const timing=make('section',undefined,'panel');
    timing.append(make('h2','Review timing'));
    const peak=info.peak;
    if (peak) {
      timing.append(make('p',peak.reviews.length+' of '+info.dated+' dated reviews in the busiest observed two-day window.'),
        make('p',analysis.formatDay(peak.start)+' – '+analysis.formatDay(peak.end),'muted'),
        keyed('View reviews in this window',()=>selectEvidence('peak','Reviews in this window',peak.reviews),'peak'));
    } else timing.append(make('p','No supported dates in the loaded reviews.'));
    timing.append(make('p','Dates reflect the loaded sample. Promotions and launches can bunch reviews together.','muted'));
    info.matches.forEach((group,i)=>wording.append(keyed('Group '+(i+1)+' · '+group.length+' reviews',()=>{
      selectEvidence(group[0].id,'Compare shared wording',group);
    },'group-'+group[0].id)));
    grid.append(wording,timing);
    const group=info.matches.find(g=>g[0].id===selection);
    if(selectedEvidence)showRows(selectedEvidence.title,selectedEvidence.rows);
    else if(group)showRows('Compare shared wording',group);
    else showRows('Review evidence');
    if (restore) ([...dialog.querySelectorAll('[data-focus-key]')].find(b=>b.dataset.focusKey===restore) || close).focus();
  }
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const clamp = n => Math.min(1, Math.max(0,n));
  let progress=0, velocity=0, goal=0, frame=0, last=0, origin, pendingClose;
  function paint(p) {
    if (!origin || !dialog.open) return;
    const rect=dialog.getBoundingClientRect(), t=clamp(p), rest=1-t;
    const edge=(v)=>Math.max(0,v)*rest+'px';
    dialog.style.setProperty('--morph-clip','inset('+[
      edge(origin.top-rect.top),edge(rect.right-origin.right),
      edge(rect.bottom-origin.bottom),edge(origin.left-rect.left)
    ].join(' ')+' round '+(26+6*t)+'px)');
    dialog.style.setProperty('--content-in',String(clamp((t-.27)/.57)));
    dialog.style.setProperty('--veil',String(t*.2));
    dialog.style.setProperty('--content-rise',(Math.max(0,1-t)*14-Math.max(0,p-1)*45)+'px');
  }
  function clearPaint() {
    for (const key of ['--morph-clip','--content-in','--veil','--content-rise']) dialog.style.removeProperty(key);
  }
  function stop() {
    cancelAnimationFrame(frame); frame=0; last=0; velocity=0;
  }
  function step(now) {
    const dt=Math.min(.032,(now-last)/1000);
    last=now;
    // Integrate in small steps so a dropped frame cannot destabilize the spring.
    const steps=Math.max(1,Math.ceil(dt/.004)), h=dt/steps;
    for (let i=0;i<steps;i++) {
      velocity+=(400*(goal-progress)-29*velocity)*h;
      progress+=velocity*h;
    }
    paint(progress);
    if (Math.abs(goal-progress)<.002 && Math.abs(velocity)<.025) {
      stop(); progress=goal;
      if(goal) clearPaint();
      else pendingClose?.();
    } else frame=requestAnimationFrame(step);
  }
  function spring(to) {
    goal=to;
    if (!frame) { last=performance.now(); frame=requestAnimationFrame(step); }
  }
  function show() {
    refresh();
    if (dialog.open) {
      if (!goal) { pendingClose=null; spring(1); close.focus({preventScroll:true}); }
      return;
    }
    if (recoil) { cancelRecoil(); position(pinned); }
    origin = widget.hidden ? null : widget.getBoundingClientRect();
    render(); dialog.showModal();
    if (origin && !motion.matches) {
      widget.classList.add('morphing');
      progress=0; paint(progress); spring(1);
    } else { progress=goal=1; widget.classList.add('morphing'); }
    close.focus({preventScroll:true});
  }
  function hide(target,instant=false) {
    if (!dialog.open) return;
    const finish=()=>{
      stop(); pendingClose=null; goal=progress=0;
      dialog.close(); clearPaint(); widget.classList.remove('morphing');
      if(target) {
        target.setAttribute('tabindex','-1');
        target.scrollIntoView({block:'center'}); target.focus({preventScroll:true});
      } else if(!widget.hidden) open.focus({preventScroll:true});
    };
    if (instant || widget.hidden || motion.matches) {finish(); return;}
    if (!goal && pendingClose) return;
    origin=widget.getBoundingClientRect();
    widget.classList.add('morphing');
    pendingClose=finish; paint(progress); spring(0);
  }
  motion.addEventListener('change',event=>{
    if (!event.matches || !frame) return;
    if (!goal) pendingClose?.();
    else { stop(); progress=1; clearPaint(); }
  });

  dialog.addEventListener('cancel',event=>{event.preventDefault();hide();});
  chrome.runtime.onMessage.addListener(message=>{
    if(message!=='falsify-open')return;
    dismissed=false; show();
  });
  new MutationObserver(schedule).observe(document.body,{subtree:true,childList:true,characterData:true});
  addEventListener('resize',()=>{ cancelRecoil(); place(); });
  addEventListener('scroll',place,{passive:true});
  addEventListener('popstate',refresh);
  refresh();
})();
