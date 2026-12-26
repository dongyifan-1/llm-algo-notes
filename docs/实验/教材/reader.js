// No requests or accounts. Only an explicit save writes a note to this browser.
(() => {
  function demo(root) {
    root.innerHTML = `<div class="loss-controls">
      <span class="loss-kicker">下一词元预测　/　交叉熵</span>
      <div class="loss-line">北京是中国的首<span>都</span></div>
      <label>给「都」的概率 <b></b>
        <input aria-label="给都的概率，百分比" type="range" min="1" max="100" value="40">
      </label>
      <div class="loss-presets"><button type="button" data-p="40">模型 A　40%</button><button type="button" data-p="90">模型 B　90%</button></div>
    </div>
    <div class="loss-chart">
      <div>交叉熵损失 <output aria-live="polite"></output></div>
      <svg viewBox="0 0 236 128" role="img" aria-label="横轴为真实词元概率，纵轴为损失。概率越高，损失越低。">
        <path class="grid" d="M23 10H225 M23 59H225 M23 108H225 M23 10V108"/>
        <text x="4" y="14">5</text><text x="4" y="109">0</text>
        <text x="20" y="124">0</text><text x="115" y="124">50%</text><text x="199" y="124">100%</text>
        <path class="curve"/><path class="guide"/><circle r="5"/>
      </svg>
    </div>`;
    const find = selector => root.querySelector(selector);
    const input = find("input");
    const xy = n => [23 + 2.02 * n, 108 + 19.6 * Math.log(n / 100)];
    find(".curve").setAttribute("d","M" + Array.from({length:100},(_,i) => xy(i+1).join(",")).join(" L"));
    const buttons = root.querySelectorAll("button");
    function show(){
      const n = Number(input.value);
      find("b").textContent = n + "%";
      find("output").textContent = (-Math.log(n / 100)).toFixed(4);
      const [x,y]=xy(n);
      find("circle").setAttribute("cx",x);
      find("circle").setAttribute("cy",y);
      find(".guide").setAttribute("d","M23 "+y+" H"+x+" V108");
      for (const b of buttons) b.setAttribute("aria-pressed", b.dataset.p===input.value);
    }
    for (const b of buttons) b.onclick=()=>{ input.value=b.dataset.p; show(); };
    input.oninput=show;
    show();
  }
  function notebook(host) {
    const key="llm-algo-notes.book.notes.v1";
    host.innerHTML = `<label>选择章节<select></select></label>
      <label>用自己的话总结<textarea rows="6" maxlength="20000" placeholder="哪一步我能独立算出？哪一步还不确定？"></textarea></label>
      <button type="button" class="md-button md-button--primary">保存在此浏览器</button>
      <button type="button" class="md-button">导出全部笔记</button>
      <output aria-live="polite"></output>`;
    const select = host.querySelector("select"), area = host.querySelector("textarea");
    const [save,download]=host.querySelectorAll("button");
    const status=host.querySelector("output");
    for(let i=0;i<=26;i++) select.add(new Option(i?"第 "+i+" 章":"基础篇",i));
    const read = () => JSON.parse(localStorage.getItem(key)||"{}") || {};
    const fail = "当前无法访问浏览器存储，请先复制笔记到本地文件。";
    const chapter=new URLSearchParams(location.search).get("chapter");
    let active=/^(?:[0-9]|1[0-9]|2[0-6])$/.test(chapter) ? chapter : "1", dirty=false;
    const load=()=>{
      try {
        const all=read();
        area.value=all[active]||"";
        status.textContent=area.value?"已读取这章的本地笔记。":"这章还没有笔记。";
        dirty=false;
      } catch { status.textContent=fail; }
    };
    select.value=active;
    load();
    area.oninput=()=>{dirty=true; status.textContent="有未保存的内容。";};
    select.onchange=()=>{
      if(dirty){select.value=active; status.textContent="切换章节前，请先保存当前笔记。";return;}
      active=select.value; load();
    };
    save.onclick=()=>{
      try{
        const all=read();
        if(!area.value.trim()){status.textContent="请先写下一句总结。";return;}
        all[active]=area.value;
        localStorage.setItem(key,JSON.stringify(all));
        dirty=false;
        status.textContent="已保存到此浏览器，共 "+Object.keys(all).length+" 章。";
      } catch { status.textContent=fail; }
    };
    download.onclick=()=>{
      try {
        const all=read();
        if (dirty && area.value.trim()) all[active]=area.value;
        const notes=Object.entries(all).map(([i,body])=>"## "+select.options[Number(i)].text+"\n\n"+body+"\n");
        if(!notes.length){status.textContent="还没有可以导出的笔记。";return;}
        const link=document.createElement("a");
        link.download="大模型算法学习笔记.md";
        link.href=URL.createObjectURL(new Blob(["# 大模型算法学习笔记\n\n",notes.join("\n")],{type:"text/markdown;charset=utf-8"}));
        link.click();
        setTimeout(()=>URL.revokeObjectURL(link.href),5000);
        status.textContent="已生成 Markdown 文件。";
      } catch { status.textContent=fail; }
    };
    window.addEventListener("beforeunload", e=>{if(dirty){e.preventDefault();e.returnValue="";}});
  }
  const current = location.pathname.match(/\/ch(\d{2})\/?$/);
  if (current) {
    for (const link of document.querySelectorAll("article a[href]")) {
      if (decodeURI(link.pathname).endsWith("/00-导航/学习笔记/")) {
        const url = new URL(link.href);
        url.searchParams.set("chapter", Number(current[1]));
        link.href=url.href;
      }
    }
  }
  document.querySelectorAll(".loss-demo").forEach(demo);
  document.querySelectorAll(".study-notes").forEach(notebook);
})();
