"use strict";
(() => {
  const cases = window.ORCA_DATA;
  const $ = (query, parent = document) => parent.querySelector(query);
  const cards = [];
  let current = 0, active = null, frame = 0, generation = 0;
  const speed = $("#speed");
  const notice = $("#notice");
  const draw = Object.keys(cases).filter(key => cases[key].draw > 0)
    .sort((a, b) => cases[a].draw - cases[b].draw);
  const groups = [
    ["Background", [["W016","W017"]]],
    ["Humpback", [["W133","W132"]]],
    ["Southern Resident", [["W194","W191"]]],
    ["Sweeps", [["W001","W002"]]],
    ["Across sites", [["W016","W159"],["W133","W173"],["W194","W184"],["W001","W155"]]],
    ["Random sample", Array.from({length:6}, (_, i) => draw.slice(2*i, 2*i+2))]
  ];

  function update(t) {
    current = Math.min(Math.max(0, t), 5);
    cards.forEach(c => {
      c.cursor.style.left = (100 * current / 5) + "%";
      c.seek.value = current;
      c.time.textContent = current.toFixed(2) + " s";
    });
  }
  function showPlaying(card) {
    cards.forEach(c => {
      c.el.classList.toggle("playing", card === c);
      c.play.textContent = (card === c ? "Pause " : "Play ") + c.name;
      c.play.setAttribute("aria-label",(card === c ? "Pause " : "Play ") + c.name);
      c.play.setAttribute("aria-pressed",String(card === c));
    });
  }
  function stop() {
    generation++;
    cancelAnimationFrame(frame);
    if (active) {
      active.audio.pause();
      update(active.audio.currentTime);
    }
    active = null;
    showPlaying(null);
  }
  function seek(t) {
    update(t);
    cards.forEach(c => { if (c.audio.readyState > 0) c.audio.currentTime = current; });
  }
  function reset() { stop(); seek(0); notice.textContent = ""; }
  function tick() {
    if (!active) return;
    update(active.audio.currentTime);
    frame = requestAnimationFrame(tick);
  }
  async function toggle(c) {
    const same = c === active;
    stop();
    if (same) return;
    if (current >= 4.995) seek(0);
    active = c;
    const id = generation;
    notice.textContent = "";
    showPlaying(c);
    try {
      c.audio.currentTime = current;
      c.audio.playbackRate = Number(speed.value);
      await c.audio.play();
      if (id === generation) tick();
    } catch (e) {
      if (id !== generation) return;
      stop();
      notice.textContent = "Could not play this clip. Open the WAV link or reload the complete folder.";
    }
  }
  function load(c, key) {
    const r = cases[key];
    c.select.value = key;
    $(".chosen",c.el).textContent = key + " · " + r.label;
    c.select.title = key + " · " + r.label;
    c.el.dataset.clip = key;
    const pop = $(".population",c.el);
    pop.hidden = !r.population;
    pop.textContent = r.population ? "Archive population · " + r.population + " (" + r.ecotype + ")" : "";
    c.image.src = r.image || "spectra/" + key + ".png";
    c.image.alt = key + ", " + r.label + ", spectrogram from 0 to 5 seconds, 0 to 7.5 kHz.";
    c.audio.src = r.wav || "audio/" + key + ".wav";
    c.save.href = c.audio.src;
    c.save.download = key + ".wav";
    c.save.setAttribute("aria-label","Download " + key);
    $(".meta", c.el).textContent = r.origin + " · " + r.site + " · " + r.offset.toFixed(2) + " s into file";
    $(".level", c.el).textContent = "L₁₀  " + r.low.toFixed(2).replace("-", "−") + " dB re FS";
    for (const [field,n] of [["full",3],["split",30]]) {
      const el = $("." + field, c.el);
      el.textContent = r[field] === null ? "—" : r[field] + " / " + n;
      el.classList.toggle("flagged",r[field] > 0);
    }
    c.audio.load();
  }
  function selectGroup() {
    groups.forEach(([label, pairs, btn]) => {
      const i = pairs.findIndex(pair => cards.every((c, k) => pair[k] === c.select.value));
      btn.setAttribute("aria-pressed",String(i >= 0));
      btn.textContent = label + (pairs.length === 1 ? "" : i < 0 ? " ›" : "  " + (i+1) + "/" + pairs.length + " ›");
    });
  }
  for (const [name, key] of [["A","W016"],["B","W017"]]) {
    const el = $("#card").content.firstElementChild.cloneNode(true);
    $("#cards").appendChild(el);
    const card = {name, el, select:$("select",el), save:$(".save",el), image:$("img",el),
      audio:$("audio",el), play:$(".play",el), time:$(".position",el),
      cursor:$(".marker",el), seek:$("input",el)};
    cards.push(card);
    $(".identifier", el).textContent = name;
    card.select.setAttribute("aria-label","Select clip " + name);
    card.seek.setAttribute("aria-label","Seek both clips from panel " + name);
    for (const [id, r] of Object.entries(cases)) {
      card.select.add(new Option(id + " · " + r.label + (r.ecotype ? " · " + r.ecotype : ""), id));
    }
    card.select.addEventListener("change",() => {
      reset(); load(card,card.select.value); selectGroup();
    });
    card.seek.addEventListener("input",() => seek(Number(card.seek.value)));
    card.play.addEventListener("click",() => toggle(card));
    card.audio.addEventListener("ended",() => { if (active === card) reset(); });
    load(card,key);
  }
  groups.forEach(group => {
    const btn=document.createElement("button");
    btn.type="button";
    $("#presets").appendChild(btn);
    group.push(btn);
    const pairs=group[1];
    btn.addEventListener("click",() => {
      const i=pairs.findIndex(pair => cards.every((c,j) => c.select.value === pair[j]));
      reset();
      pairs[(i+1)%pairs.length].forEach((key,j) => load(cards[j],key));
      selectGroup();
    });
  });
  selectGroup();
  reset();
  $("#reset").addEventListener("click", reset);
  speed.addEventListener("change",() => {
    $(".speed .chosen").textContent = speed.value + "×";
    cards.forEach(c => { c.audio.playbackRate=Number(speed.value); });
  });
  document.addEventListener("keydown", e => {
    if (e.repeat || e.altKey || e.ctrlKey || e.metaKey || e.target.tagName === "SELECT") return;
    const c = cards.find(x => x.name === e.key.toUpperCase());
    if (c) { e.preventDefault(); toggle(c); }
  });
})();
