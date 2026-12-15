<div align="center">
  <img src="logo.png" width="190" alt="OVEHA">
  <h1>OVEHA</h1>
  <strong>One clue. A different dictionary for every word.</strong>
  <p>Windows · Python · Optional NVIDIA CUDA</p>
  <a href="https://github.com/flowlord/OVEHA/archive/refs/heads/main.zip"><strong>Download the Windows source bundle</strong></a> · <a href="#your-first-puzzle">Make your first puzzle</a>
</div>

<br>

> **Meet me where the river meets the sea.**  
> *Velora nis falden mora elun tavren piri sael.*

In this illustration, the first **the** becomes **mora** and the second becomes **piri**. A solver looking for repeated words loses a familiar shortcut. OVEHA draws a different fictional dictionary for each recognized word and saves the sequence in a portable `.ove` key.

Write a field note for an escape room, a coded transmission for an alternate reality game, or a line of dialogue in a fictional language. Keep the key for the reveal.

## Shape the language

Version 1.5 gives you control over how much space each generated word takes. Choose a range for flowing prose or an exact length for a puzzle grid.

| Design goal | Minimum letters | Maximum letters |
| --- | ---: | ---: |
| Short words for a printed clue | 4 | 7 |
| Six cells per word | 6 | 6 |
| Mixed lengths (default) | 4 | 16 |
| Long inscriptions | 12 | 24 |

The minimum starts at 4 and the maximum starts at 6. Both go up to 32. Settings apply to new dictionaries. To use one length throughout a puzzle, keep only dictionaries made with that setting in `DF`.

## Your first puzzle

1. **Install.** Extract the ZIP into a writable folder. With Python 3.12 x64 and Tcl/Tk installed, double-click `install.cmd`. The first run downloads dependencies into a local virtual environment. The installer tries CuPy when it detects an NVIDIA driver. CPU generation is available automatically.
2. **Generate.** Open **Dictionaries**, enter **8**, pick the lengths and click **Generate**. Wait for completion. Each file contains 370,105 unique invented words with the bundled English list.
3. **Encode.** Open **Encryption**, enter the eight-word clue above and choose **Encrypt**. Copy the result and keep the new file in `keys/`. Each run can produce a different message.
4. **Reveal.** Open **Decryption**, click **Paste**, then **Decrypt** and select the matching message key. Keep spacing, punctuation and line breaks intact. Use **Copy** to take the restored message back to your editor.

Unknown words and detected names stay visible. Name detection uses capitalization and a small name list, so check the output before handing a clue to players.

## Inside a key

| Location | Contents |
| --- | --- |
| `DR/EN.txt` | English reference list. Keep the same line order on both computers. |
| `DF/` | Generated dictionaries named by the SHA-512 digest of their contents. |
| `keys/*.ove` | ZIP archives containing the selected dictionaries and a manifest recording positions, language, case and the message digest. |

**Sharing a puzzle?** Give players the coded text. Anyone with the message key and matching reference list can restore the words. OVEHA is designed for puzzles. Use dedicated encryption software for confidential data.

**Export .ove** in Dictionaries backs up the whole collection. For decryption, select the key created by **Encrypt**. A key includes one full dictionary per recognized word, so longer messages produce larger files. Start small before generating a batch of up to 10,000 dictionaries.

## Credits

The generator learns letter patterns from [dwyl/english-words](https://github.com/dwyl/english-words) using character trigrams inspired by [MachineMots](https://github.com/flowlord/MachineMots). The [word list license](EN-LICENSE.md) accompanies the English data.

<img src="oa_background.png" width="100%" alt="">
