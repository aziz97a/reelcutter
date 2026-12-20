"use strict";
const $ = id => document.getElementById(id);
const video = $("source"), dialog = document.querySelector("dialog");
let editing = false, project, changes = {}, playing = false, lastJobs = "", projectKey;
function notice(error) { $("notice").textContent = error.message || error; }
async function request(url, data) {
  const res = await fetch(url, data === undefined ? {} : {
    method:"POST", headers:{"X-ReelCutter":"studio"}, body:data instanceof File ? data : JSON.stringify(data)
  });
  const obj = await res.json();
  if (!res.ok) throw Error(obj.error || "Request failed");
  return obj;
}
function choices(select, items) {
  select.replaceChildren(...Object.entries(items).map(([key,name]) => new Option(name,key)));
}
function mask() {
  const box = $("mask"), pos = Number($("position").value);
  $("percent").value = pos + "%";
  $("slider").hidden = $("mode").value !== "center_crop";
  box.hidden = $("slider").hidden || !video.videoWidth;
  if (box.hidden) return;
  const ratio = video.videoWidth / video.videoHeight / (9/16);
  const w = Math.min(100,100/ratio), h = Math.min(100,100*ratio);
  Object.assign(box.style,{width:w+"%",height:h+"%",left:(100-w)*pos/100+"%",top:(100-h)*pos/100+"%"});
}
let titleSize = null, captionSize = null;
let defaults = {custom:72,neon:72,minimal:62,punch:86};
let captionDefaults = {...defaults};
async function loadSizes(){
  try {
    defaults=await request("/title-sizes");
    captionDefaults=await request("/caption-sizes");
    $("captionSize").disabled=false;
    $("titleSize").disabled=false;
    $("upgrade").hidden=true;
  } catch {
    $("captionSize").disabled=true;
    $("titleSize").disabled=true;
    $("upgrade").hidden=false;
  }
  style();
}
function previewTitle() {
  $("titlePanel").hidden = !$("hook").checked;
  const size = titleSize ?? defaults[$("preset").value];
  $("sizeHint").textContent=$("titleSize").disabled
    ?"Restart Studio after the queue finishes, then refresh to enable this slider."
    :"Approximate preview · applies only to the opening title.";
  $("titleSize").value = size;
  $("sizeValue").value = size + (titleSize === null ? " (default)" : "");
  const preview = $("titlePreview");
  preview.textContent = editing && $("title").value.trim() || "Your opening title";
  preview.style.fontSize = size / 10.8 + "cqw";
}
$("titleSize").oninput = () => { titleSize=+$("titleSize").value; previewTitle(); };
$("resetSize").onclick = () => { titleSize=null; previewTitle(); };
$("title").oninput = previewTitle;
$("captionSize").oninput = () => { captionSize=+$("captionSize").value; style(); };
$("resetCaption").onclick = () => { captionSize=null; style(); };
function style() {
  previewTitle();
  const size=captionSize ?? captionDefaults[$("preset").value];
  $("captionPanel").hidden=!$("captions").checked;
  $("captionSize").value=size;
  $("captionValue").value=size+(captionSize===null?" (preset)":"");
  $("sample").style.fontSize=size/10.8+"cqw";
  $("sample").className = $("preset").value;
  $("sample").hidden = !$("captions").checked;
  $("tradeoff").hidden = !$("fast").checked;
  mask();
}
for(const id of ["mode","position","preset","captions","fast","hook"]) $(id).oninput = style;
function seek(time) {
  playing = false;
  video.pause();
  if (video.readyState) video.currentTime = time;
}
function tokens() {
  const a = +$("start").value, b = +$("end").value;
  $("tokens").replaceChildren();
  project.words.forEach((word,i) => {
    if (word.end <= a || word.start >= b) return;
    const field = document.createElement("input");
    field.value = changes[i] ?? word.word.trim();
    field.dir = "auto"; field.size = Math.max(3,field.value.length+1);
    field.maxLength = 250; field.dataset.index = i;
    field.setAttribute("aria-label","Caption at " + word.start + " seconds");
    field.onfocus = () => seek(word.start);
    field.oninput = () => { changes[i] = field.value; field.size = Math.max(3,field.value.length+1); };
    $("tokens").append(field);
  });
}
function chooseClip() {
  const clip = project.clips[$("clips").value];
  $("videoNote").textContent="";
  $("submit").textContent="Queue edited reel →";
  changes = {};
  for(const key of ["start","end","title"]) $(key).value = clip[key];
  seek(clip.start); tokens(); previewTitle();
}
async function loadProject(saved=null) {
  const key = $("projects").value;
  project = null; $("editFields").hidden = true;
  video.pause(); playing = false;
  if(!key) return;
  const query = "?key=" + encodeURIComponent(key);
  const data = await request("/project"+query);
  if(key !== $("projects").value) return;
  project = data; projectKey = key;
  choices($("clips"),project.clips.map((c,i)=> (i+1)+". "+c.title));
  $("editFields").hidden = false;
  $("videoNote").textContent = "";
  video.src = "/video"+query;
  if(saved){
    $("clips").value=String(saved.clip);
    if($("clips").selectedIndex<0) throw Error("Original clip is no longer in this project.");
    for(const key of ["start","end","title","mode","preset"]) $(key).value=saved[key] ?? data.clips[saved.clip][key];
    $("position").value=Math.round((saved.position ?? .5)*100);
    $("captions").checked=saved.captions ?? true;
    $("hook").checked=!!saved.hook;
    $("fast").checked=!!saved.fast;
    titleSize=saved.title_size ?? null;
    captionSize=saved.caption_size ?? null;
    changes={...saved.changes};
    tokens(); style();
  } else { chooseClip(); mask(); }
}
video.onloadedmetadata = () => {seek(+$("start").value);mask();};
video.onerror = () => $("videoNote").textContent = "Browser cannot play this codec. You can still edit by timestamp and render an MP4.";
video.ontimeupdate = () => {
  if(!project) return;
  if(playing && video.currentTime >= +$("end").value) {video.pause(); playing=false;}
  for(const field of $("tokens").children) {
    const word = project.words[field.dataset.index];
    field.classList.toggle("active",video.currentTime >= word.start && video.currentTime < word.end);
  }
};
$("play").onclick = () => {seek(+$("start").value);playing=true;video.play().catch(notice);};
for(const [id,key] of [["markIn","start"],["markOut","end"]]) {
  $(id).onclick = () => { $(key).value = video.currentTime.toFixed(2);tokens(); };
  $(key).onchange = () => {seek(+$(key).value);tokens();};
}
$("clips").onchange = chooseClip;
$("projects").onchange = () => loadProject().catch(notice);
async function tab(edit,saved=null) {
  editing=edit; video.pause(); notice("");
  previewTitle();
  $("batch").hidden=edit; $("editor").hidden=!edit;
  $("newTab").setAttribute("aria-pressed",!edit); $("editTab").setAttribute("aria-pressed",edit);
  $("submit").textContent = edit ? "Queue edited reel →" : "Add to queue →";
  if(!edit) return;
  const list = await request("/library");
  choices($("projects"),list);
  if(saved){
    if(!list[saved.project]) throw Error("Original video unavailable. Restore the source project to edit it.");
    $("projects").value=saved.project;
    await loadProject(saved);
    return;
  }
  if(!Object.keys(list).length) notice("Run a batch first to unlock clip editing.");
  if(project && list[projectKey]) $("projects").value=projectKey;
  else await loadProject();
}
$("editTab").onclick = () => tab(true).catch(notice);
$("newTab").onclick = () => tab(false).catch(notice);
$("files").onchange = () => $("chosen").textContent = [...$("files").files].map(f=>f.name).join(" · ");
$("submit").onclick = async () => {
  $("submit").disabled=true;
  const opts = {mode:$("mode").value,position:+$("position").value/100,preset:$("preset").value,
    captions:$("captions").checked,hook:$("hook").checked,fast:$("fast").checked,
    caption_size:captionSize,title_size:titleSize};
  try {
    if(editing) {
      if(!project) throw Error("Select a clip first.");
      const start=+$("start").value,end=+$("end").value;
      if(start<0 || end-start<1 || end>project.duration) throw Error("Select at least one second within the video.");
      await request("/queue",{...opts,project:projectKey,clip:+$("clips").value,title:$("title").value,start,end,changes});
    } else {
      const links=$("links").value.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
      const files=[...$("files").files];
      if(!links.length && !files.length) throw Error("Choose a video or paste a YouTube link.");
      for(const source of links) {
        await request("/queue",{...opts,source});
        $("links").value = $("links").value.trim().split(/\r?\n/).slice(1).join("\n");
      }
      for(const file of files) {
        notice("Importing "+file.name+"…");
        const source=await request("/upload?name="+encodeURIComponent(file.name),file);
        await request("/queue",{...opts,source,title:file.name});
        const remaining=new DataTransfer();
        for(const f of [...$("files").files].slice(1)) remaining.items.add(f);
        $("files").files=remaining.files; $("files").onchange();
      }
    }
    notice("Added to the render queue.");
  } catch(err){notice(err);} finally {$("submit").disabled=false;}
};
async function reopen(job,i){
  try {
    const saved=await request("/revision?id="+job.id+"&n="+i);
    await tab(true,saved);
    $("submit").textContent="Render new version →";
    $("videoNote").textContent="Editing "+job.outputs[i]+". Your previous MP4 will be kept.";
    $("editor").scrollIntoView({block:"start"});
  } catch(err){notice(err);$("notice").scrollIntoView();}
}
function preview(job,i) {
  video.pause();
  const url="/export?id="+job.id+"&n="+i;
  $("final").src=url; $("save").href=url; $("save").download=job.outputs[i];
  $("editPreview").onclick=()=>{dialog.close();reopen(job,i);};
  dialog.showModal();
}
$("close").onclick=()=>dialog.close();
dialog.onclose=()=>{$("final").pause();$("final").removeAttribute("src");};
function display(jobs) {
  const list=$("jobs");
  list.replaceChildren();
  $("count").textContent=jobs.filter(j=>["Queued","Running"].includes(j.state)).length+" active";
  if(!jobs.length) list.textContent="Your clips will appear here for preview and download.";
  for(const job of jobs.slice().reverse()){
    const row=document.createElement("article");
    function add(tag,text,action) {
      const el=document.createElement(tag); el.textContent=text;
      if(action) el.onclick=action;
      row.append(el);
    }
    add("div",job.label);
    if(["Running","Queued","Done"].includes(job.state)){
      const fallback={Preflight:1,Importing:3,Transcribing:18,Scoring:38,Cutting:60,Reframing:66,Rendering:91};
      const value=job.percent ?? (job.state==="Done"?100:fallback[job.detail]||0);
      const line=document.createElement("div");
      line.className="row progressLabel";
      const stage=document.createElement("span"), amount=document.createElement("strong");
      stage.textContent=job.state==="Running"?job.detail:[job.state,job.detail].join(" ");
      amount.textContent=value+"%";
      line.append(stage,amount);
      const bar=document.createElement("progress");
      bar.max=100; bar.value=value;
      bar.setAttribute("aria-label",job.label+" · "+stage.textContent);
      bar.title="Estimated progress across processing stages";
      row.append(line,bar);
    } else add("p",job.state+"  "+job.detail);
    job.outputs.forEach((name,i)=>{
      const actions=document.createElement("div");
      actions.className="reelActions";
      const watch=document.createElement("button"), edit=document.createElement("button");
      watch.textContent="▶ "+name; watch.onclick=()=>preview(job,i);
      edit.textContent="Edit reel"; edit.className="editReel";
      edit.setAttribute("aria-label","Edit reel "+name);
      edit.onclick=()=>reopen(job,i);
      actions.append(watch,edit);row.append(actions);
    });
    if(job.state==="No matches"){
      add("button","Render up to 3 best without cutoff",()=>request("/change",{id:job.id,action:"top_three"}).catch(notice));
    }
    if(["Queued","Failed","Cancelled","Interrupted","No matches"].includes(job.state)){
      const action=job.state==="Queued"?"cancel":"retry";
      add("button",action==="cancel"?"Cancel":"Retry",()=>request("/change",{id:job.id,action}).catch(notice));
    }
    list.append(row);
  }
}
async function poll(){
  try {
    const jobs=await request("/jobs");
    $("online").textContent="● Local";
    const hash=JSON.stringify(jobs);
    if(hash!==lastJobs){display(jobs);lastJobs=hash;}
  } catch { $("online").textContent="Offline"; }
  setTimeout(poll,1600);
}
style();loadSizes();poll();
