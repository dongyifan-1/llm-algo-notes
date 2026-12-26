// Progressive enhancement. The question and worked answer remain readable without JS.
(() => {
  const render = () => {
    for (const host of document.querySelectorAll(".prep-practice[data-answer]")) {
      if (host.childElementCount) continue;
      const form = document.createElement("form");
      form.className = "prep-answer";
      const label = document.createElement("label");
      label.textContent = "我的答案";
      const input = document.createElement("input");
      input.type = "text";
      input.autocomplete = "off";
      input.maxLength = 32;
      input.placeholder = "输入数字";
      label.append(input);
      const submit = document.createElement("button");
      submit.className = "md-button md-button--primary";
      submit.type = "submit";
      submit.textContent = "检查答案";
      const note = document.createElement("output");
      note.setAttribute("aria-live", "polite");
      form.append(label, submit, note);
      form.addEventListener("submit", event => {
        event.preventDefault();
        const text = input.value.normalize("NFKC").trim().replace("−", "-");
        const match = text.match(/^([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(%)?$/);
        if (!match) {
          note.textContent = "请填一个数字，例如 2、0.5 或 50%。";
          return;
        }
        const value = Number(match[1]) / (match[2] ? 100 : 1);
        if (Math.abs(value - Number(host.dataset.answer)) < 1e-9) {
          note.textContent = "答对了！试着说出你的算法，再和下方思路对照。";
        } else {
          note.textContent = "再算一次。" + host.dataset.hint;
        }
      });
      input.addEventListener("input", () => { note.textContent = ""; });
      host.append(form);
    }
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", render);
  } else {
    render();
  }
})();
