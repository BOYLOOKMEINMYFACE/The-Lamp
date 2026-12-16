/* Runs formFinding.py in the browser, off the main thread, through webBridge.py.
   index.html posts {id, action, ...} and gets back {id, result} or {id, error}. */
"use strict";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/";
const SCRIPTS = ["formFinding.py", "lampInflater.py", "peakDetection.py", "stripSplitter.py", "webBridge.py"];
let python, bridge;

async function getText(path) {
  const response = await fetch(path, {cache: "no-cache"});
  if (!response.ok) throw new Error("Could not load " + path + ". Upload it next to index.html.");
  return response.text();
}

async function boot() {
  importScripts(PYODIDE + "pyodide.js");
  const texts = Promise.all(SCRIPTS.map(getText));
  texts.catch(() => {});  // reported by the await below
  python = await loadPyodide({indexURL: PYODIDE});
  await python.loadPackage(["numpy", "scipy"]);
  python.FS.mkdirTree("/lamp");
  (await texts).forEach((text, i) => python.FS.writeFile("/lamp/" + SCRIPTS[i], text));
  python.runPython("import sys; sys.path.insert(0, '/lamp')");
  bridge = python.pyimport("webBridge");
}
const ready = boot();
ready.catch(() => {});

const actions = {
  defaults: () => JSON.parse(bridge.defaults()),
  // Decoded recordings in, peaks kept in Python under this source id
  addSource({source, audio}) {
    for (const {name, samples} of audio) bridge.add_audio(name, samples);
    bridge.add_source(source);
  },
  build: ({source, settings}) => JSON.parse(bridge.build(source, JSON.stringify(settings)))
};

// One message at a time, in order
let queue = Promise.resolve();
onmessage = ({data}) => {
  queue = queue.then(async () => {
    try {
      await ready;
      postMessage({id: data.id, result: await actions[data.action](data)});
    } catch (err) {
      console.error(err);
      // A Python traceback ends with "ValueError: the message"
      const last = String(err.message || err).trim().split("\n").pop();
      postMessage({id: data.id, error: last.replace(/^(ValueError|SystemExit): /, "")});
    }
  });
};
