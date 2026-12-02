// The part of the plugin that runs in Omniscient. Omniscient imports the copy the
// owner approved and calls activate(prophet) once per page load.
export function activate(prophet) {
  // A button by the message field.
  prophet.ui.composerButton({
    icon: "spark",
    title: "Say hello",
    onClick() {
      const { greeting, send_at_once } = prophet.settings();
      if (send_at_once) prophet.composer.send(greeting);
      else prophet.composer.insert(greeting);
    },
  });

  // A section in Settings: what was sent and answered on this page.
  let log;
  prophet.ui.settingsSection({
    title: "Hello: this page",
    render(body) {
      log = document.createElement("p");
      log.className = "hint";
      log.textContent = "Nothing sent yet.";
      body.append(log);
    },
  });
  // A page of its own in the menu, under Plugins: what was sent from this page.
  const texts = [];
  let list;
  const draw = () => {
    if (!list) return;
    list.replaceChildren(...(texts.length ? texts : ["Nothing sent yet."]).map((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      return li;
    }));
  };
  prophet.ui.page({
    id: "log",
    title: "Hello",
    icon: "list",
    render(body) {
      list = document.createElement("ul");
      list.className = "space-y-1 text-sm";
      body.append(list);
      draw();
    },
  });

  let answers = 0;
  const show = () => { if (log) log.textContent = `Sent ${texts.length}, answers ${answers}.`; };
  prophet.on("sent", ({ text }) => { texts.push(text); show(); draw(); });
  prophet.on("message", (m) => { if (m.role === "assistant") { answers += 1; show(); } });
}
