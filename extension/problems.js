// What went wrong, in words for the user. The engine's own messages are for finding faults.

const KNOWN = [
  [/webgpu|gpu adapter/i, 'Chrome cannot use your graphics card', 'Open Chrome settings, go to System, turn on graphics acceleration, and restart Chrome.'],
  [/restricts capturing|no active browser tab/i, 'Subtitles cannot run on this page', 'Chrome does not allow it here. Open a tab with a video and try again.'],
  [/capture tab audio|audio capture/i, 'Chrome did not share the sound of this tab', 'Reload the page and try again.'],
  [/subtitle overlay/i, 'Subtitles cannot be shown on this page', 'Reload the page and try again.'],
  [/SHA-256|size mismatch/i, 'The speech file is damaged', 'Try again. Only the damaged part is downloaded again.'],
  [/^HTTP 4\d\d /, 'The speech file was not found', 'Check the download address in Settings, under Download link and licences.'],
  [/^HTTP |failed to fetch|network|ended too early/i, 'The download stopped', 'Check your internet connection and try again. It continues where it stopped.'],
  [/quota|no space/i, 'There is not enough free space', 'The speech file needs about 300 MB. Free up some space and try again.'],
];

/** { title, text, gpu } for a message of the engine or the browser. */
export function explain(message) {
  const m = String(message || '');
  const hit = KNOWN.find(([test]) => test.test(m));
  // A lost device is a graphics card that worked: starting again is enough.
  if (/device lost/i.test(m)) return { title: 'The graphics card stopped responding', text: 'Try again. If it happens often, restart Chrome.' };
  if (hit) return { title: hit[1], text: hit[2], gpu: hit === KNOWN[0] };
  return { title: 'Subtitles stopped', text: `Try again. Chrome said: ${m}` };
}
