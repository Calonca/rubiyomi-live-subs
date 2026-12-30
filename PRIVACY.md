# Privacy of Rubiyomi Live Subs

*Last changed on 29 December 2026.*

The people who make this extension collect nothing. There is no account, no statistics, no
advertising and no server of ours. The extension listens to a tab only after you press
**Start subtitles**, and stops when you press **Stop subtitles** or close the tab.

## What stays on your computer

- **The sound.** Your own graphics card turns it into text. It is never recorded or sent.
- **The subtitles.** The words in them are found on your computer. What a flashcard service gets, if you
  choose one, is in the table below. They are kept in the memory of the page, and are gone when you
  close or reload it. Subtitles in other languages than Japanese are never sent anywhere. On
  **Automatic**, only a line with kana counts as Japanese here.
- **What you watch.** The popup shows the site and the title of the tab, and does not keep them. The
  extension sends neither the title nor the address of a page.

## What goes where, and when

| To | When | What |
|---|---|---|
| Hugging Face | At the first start, or when you press Download | A request for the speech file. As with every download, the server sees your internet address. |
| jpdb.io as the flashcard app | After you agree | Your access key, to read your decks. When you grade, add or mark a word: the word and your choice. The subtitle line goes with a word you add, and with a word you mark that is in none of your decks. |
| jiten.moe as the flashcard app | After you agree | Your access key, to read your cards. While Japanese subtitles run, except for a video with copy protection: the words in them, as numbers of dictionary entries, to give them their colours. When you grade, add or mark a word: the word and your choice, and the subtitle line if the word is not one of your cards yet. |
| WaniKani | When you choose it and save your access key | Your access key, to read its word list and your progress. Your reviews, when you press Correct or Wrong. No subtitle lines. |
| Anki | When you choose it and allow it in Chrome | Goes to the AnkiConnect address in the popup, normally on this computer. An address on another computer works only with an encrypted connection (https). A card you add holds the word, its reading and meanings, and the subtitle line. Anki may copy your cards to its own service, if you set that up in Anki. |

For jpdb.io and jiten.moe you agree in the popup. Before that, no word of your subtitles is sent to them,
also if you had chosen the service in an older version. When you change back, sending stops at once.

Chrome also asks you before the extension may contact any of the flashcard apps the first time. If you
allowed one in an older version, Chrome keeps that. Removing the access key, or for Anki choosing
another flashcard app, takes the permission back.

Older versions could also send whole subtitle lines to jpdb.io or jiten.moe to find the words in them.
This version cannot, whatever was chosen there.

**Videos with copy protection.** From the moment the extension finds the protection until the page is
loaded again, nothing of that tab's subtitles is sent by itself. Only when you grade, add or mark a
word, that word and its line can be sent, as in the table.

The extension cannot look into a player that a page embeds from another website. If the page permits
that player to use copy protection, it is treated as protected while it is on the page, also when its
video is not. The exception is a player smaller than a video of the page itself that is playing with
sound. Not noticed are players that the page hides, makes very small or keeps in a separate part of
itself (a shadow root), and protection that does not use the browser's own system for it (Encrypted
Media Extensions).

A link such as "Open on jpdb.io" on the word card opens that word on the service's website when you
click it. For look-ahead on sites with a plain video file, your browser reads that file a second time
from the same site. Look-ahead stays off for videos with copy protection, also if their sound is not
encrypted: at the first sign of the protection, everything kept from their sound is dropped.

jpdb.io, jiten.moe, WaniKani, Hugging Face and Anki have their own privacy rules. They get only what
the table says. We sell nothing, share nothing with anyone else, and no person reads your data.

## YouTube

On YouTube a small script runs before the player, because YouTube loads sound early. Until you press
Start it only keeps the last few MB of loaded sound in the memory of that page, and sends nothing.

## The website

The [website of the extension](https://calonca.github.io/rubiyomi-live-subs/) runs the same speech model in
the browser. The sound of the microphone is turned into text on the computer and is not recorded. A file
opened there stays on the computer: it is kept in the memory of the page and gone when the page is closed.
The page uses no cookies and no statistics. Its one download is the speech model from Hugging Face, after
the first press on "Start subtitles" or the first opened file. The browser keeps the model until the data of
the site is deleted in the browser's settings. GitHub hosts the page and, like any web server, sees the
internet address of its visitors.

## What is stored, and how to delete it

All of it is in your Chrome profile on this computer. It is not copied to your other computers.

| Stored | How to delete it |
|---|---|
| The speech file | Settings, Speech model, **Remove** |
| Access keys and the cards read with them | Words and flashcards: choose the service, then **Remove** next to the key |
| Your settings, whether the last subtitles had Japanese lines, the size and position of the subtitles, the names and states of your Anki cards, and the unpacked dictionary | Remove the extension from Chrome |

Removing the extension deletes everything it stored. Access keys are stored without encryption, and
each is sent only to its own service, over an encrypted connection. The Anki key goes to the address you
set: on this computer, or encrypted to another one.

## Chrome Web Store

The use of the information described here complies with the
[Chrome Web Store User Data Policy](https://developer.chrome.com/docs/webstore/program-policies/policies),
including the Limited Use requirements.

## Questions

Open an [issue](https://github.com/Calonca/rubiyomi-live-subs/issues). Changes to this page are in the
history of this file.
