// dict_store.js — where the dictionary is kept in the browser's private storage (OPFS): one folder
// for each version, named after what is in it. Used by the service worker and by words_worker.js.

async function top() {
  const root = await navigator.storage.getDirectory();
  return root.getDirectoryHandle('rubiyomi-dict', { create: true });
}

export async function version() {
  const res = await fetch(new URL('dict/version.json', import.meta.url));
  if (!res.ok) throw new Error('The dictionary is missing from the extension: run tool/build.sh dict');
  return res.json();
}

const name = (v) => `words_${v.words}`;

/** The folder of this version, made if there is none. */
export async function folder() {
  return (await top()).getDirectoryHandle(name(await version()), { create: true });
}

/** Deletes what earlier versions of the extension unpacked. */
export async function forgetOld() {
  const dir = await top();
  const keep = name(await version());
  const old = [];
  for await (const [folder] of dir.entries()) if (folder !== keep) old.push(folder);
  for (const folder of old) await dir.removeEntry(folder, { recursive: true }).catch(() => {});
}
